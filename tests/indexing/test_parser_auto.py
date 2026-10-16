"""Universal automatic parser dispatcher (parsers/auto.py).

Acceptance: shape detection routes each canonical input to the matching
extractor, producing byte-identical ChunkDict output. Parity is guaranteed by
construction; these tests verify the dispatch boundary holds.

Universal parser dispatch coverage.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pytest

from daecore import parsers
from daecore.parsers import auto, builtin


def _strip_parser_trace(chunks: list) -> list:
    """Module-level helper: drop `metadata['parser_trace']` from each chunk
    (and drop `metadata` entirely if it becomes empty).

    Lets parity assertions in either dispatch-test class compare structural
    chunks against the direct extractor (which doesn't stamp parser trace).
    """
    out = []
    for c in chunks:
        c2 = dict(c)
        meta = c2.get('metadata')
        if isinstance(meta, dict) and 'parser_trace' in meta:
            meta = {k: v for k, v in meta.items() if k != 'parser_trace'}
            if meta:
                c2['metadata'] = meta
            else:
                c2.pop('metadata', None)
        out.append(c2)
    return out


@pytest.mark.parametrize('filename,prefix,body_prefix,shape', [
    ('notes.md', '', '', 'sections'),
    ('notes.md', '## Context\n\nKeep the release history.\n\n', '', 'sections'),
    ('notes.md', '', '* ', 'sections'),
    ('notes.md', '', '1. ', 'sections'),
    ('notes.md', '- \n\n', '', 'sections'),
    ('2026-09-27-notes.md', '', '', 'titled_sections'),
    ('notes.md', '---\ntitle: Release history\n---\n\n', '', 'titled_sections'),
    ('notes.txt', '', '', 'plaintext_blocks'),
])
def test_date_heading_prose_survives_auto_dispatch(tmp_path, filename, prefix, body_prefix, shape):
    first = 'The backup completed before the first deployment began.'
    second = 'The follow-up deployment waits for its recovery drill.'
    path = tmp_path / filename
    path.write_text(prefix + f'## 2026-09-20\n\n{body_prefix}{first}\n\n'
                    f'## 2026-09-27\n\n{body_prefix}{second}\n', encoding='utf-8')

    outcome = parsers.get('auto')(path, 'notes', {}, tmp_path)

    assert outcome.verdict.shape == shape
    assert outcome.disposition == 'parsed'
    bodies = '\n'.join(chunk['content'] for chunk in outcome.chunks)
    assert first in bodies and second in bodies
    extractor = getattr(builtin, f'parse_{shape}')
    assert _strip_parser_trace(outcome.chunks) == extractor(path, 'notes', {}, tmp_path)


@pytest.mark.parametrize('indent', ['', '  ', '\t'])
def test_date_heading_dash_entries_keep_existing_bullet_dispatch(tmp_path, indent):
    path = tmp_path / 'notes.md'
    path.write_text('Introductory prose does not replace the dominant bullet shape.\n\n'
                    f'## 2026-09-20\n\n{indent}- The first deployment completed.\n\n'
                    f'## 2026-09-27\n\n{indent}- The next deployment awaits review.\n', encoding='utf-8')

    outcome = parsers.get('auto')(path, 'notes', {}, tmp_path)

    assert outcome.verdict.shape == 'dated_entries'
    assert [chunk['date'] for chunk in outcome.chunks] == ['2026-09-20', '2026-09-27']
    assert _strip_parser_trace(outcome.chunks) == builtin.parse_dated_entries(path, 'notes', {}, tmp_path)


class ShapeDetectorTests(unittest.TestCase):
    """detect_shape classifies a markdown file by raw text + filename."""

    def _detect(self, content: str, filename: str = 'test.md'):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / filename
            p.write_text(content, encoding='utf-8')
            return auto.detect_shape(p, content).shape

    def test_dated_entries_with_trap(self):
        c = (
            '## 2026-01-01\n\n'
            '- TRAP (2026-01-01): a real failure mode worth recording\n'
        )
        self.assertEqual(self._detect(c), 'dated_entries')

    def test_dated_entries_with_pattern(self):
        c = '- PATTERN (2026-02-01): a reusable approach\n'
        self.assertEqual(self._detect(c), 'dated_entries')

    def test_dated_incidents(self):
        c = (
            '## 2026-04-01 - Sample incident\n\n'
            '- **Issue:** The thing broke in production\n'
            '- **Fix:** Added a check\n'
        )
        self.assertEqual(self._detect(c), 'dated_incidents')

    def test_dated_incidents_em_dash_separator(self):
        c = (
            '## 2026-04-01 — Em-dash title\n\n'
            '- **Fix:** Did the thing\n'
        )
        self.assertEqual(self._detect(c), 'dated_incidents')

    def test_h1_h2_adr_via_frontmatter(self):
        c = (
            '---\ntitle: Sample ADR\ndate: 2026-04-26\n---\n\n'
            '# Heading\n\n## Context\n\nBody.\n'
        )
        self.assertEqual(self._detect(c, 'adr.md'), 'titled_sections')

    def test_h1_h2_adr_via_filename_date(self):
        c = '## Section\n\nBody.\n'
        self.assertEqual(self._detect(c, '2026-05-13-decision.md'), 'titled_sections')

    def test_section_generic_h2(self):
        c = '# Guide\n\n## Step One\n\nDetail.\n'
        self.assertEqual(self._detect(c, 'guide.md'), 'sections')

    def test_unknown_prose_only(self):
        # No H2 headers, no bullets, no frontmatter, no date-prefixed filename.
        c = 'A paragraph of prose without any markdown structure at all.\n'
        self.assertEqual(self._detect(c, 'notes.md'), 'unknown')

    def test_dated_incidents_wins_over_section_when_both_match(self):
        # The file has H2 headers AND `- **Label:**` bullets. The stricter
        # dated_incidents classification wins so the bullet semantics apply.
        c = (
            '## 2026-04-01 - Sample incident\n\n'
            '- **Issue:** The thing broke\n'
            '- **Fix:** Did the fix\n'
        )
        self.assertEqual(self._detect(c), 'dated_incidents')

    def test_dash_first_iso_header_detected_as_incident(self):
        # `## - YYYY-MM-DD Title`: the extractor parses it (leading dash
        # stripped), so the detector must agree, not silently downgrade to
        # sections. Regression guard for the detect/extract grammar split.
        c = (
            '## - 2026-05-12 Provider webhook signature mismatch\n\n'
            '- **Issue:** inbound webhooks failed HMAC after a key rotation.\n'
            '- **Fix:** reload the webhook secret on a verification failure.\n'
        )
        self.assertEqual(self._detect(c), 'dated_incidents')

    def test_no_separator_iso_header_detected_as_incident(self):
        # `## YYYY-MM-DD Title` (no date->title separator): also parseable by the
        # extractor, so it must detect as an incident, not sections.
        c = (
            '## 2026-05-12 Downstream service rejected finished job\n\n'
            '- **Issue:** the downstream service rejected the job after it finished.\n'
            '- **Fix:** validate the request before submitting the job.\n'
        )
        self.assertEqual(self._detect(c), 'dated_incidents')

    def test_fully_localized_incident_falls_back_to_sections(self):
        # No ISO header for the detector to anchor on; the incident extractor
        # cannot date the localized headers, so the safe superset `sections`
        # wins (parse_sections preserves all content, no loss).
        c = (
            '## 2026年05月12日 - localized incident one\n\n'
            '- **Issue:** the provider API timed out for large requests.\n'
            '- **Fix:** raise the timeout and add an SLA monitor.\n\n'
            '## 2026年05月09日 - localized incident two\n\n'
            '- **Issue:** a double submit produced two jobs.\n'
            '- **Fix:** derive the idempotency key from the intent id.\n'
        )
        self.assertEqual(self._detect(c), 'sections')


class ParseAutoDispatchTests(unittest.TestCase):
    """parse_auto_outcome produces byte-identical chunks to the dispatched extractor.

    Parity is asserted modulo `metadata['parser_trace']`, which is structural
    provenance added unconditionally by the sole `auto` parser. Structural
    fields — content, source_path,
    section_path, title, date, type — must match the direct extractor exactly.
    """

    def _write(self, tmp: str, name: str, content: str) -> Path:
        p = Path(tmp) / name
        p.write_text(content, encoding='utf-8')
        return p

    # Defers to module-level _strip_parser_trace for the JsonlPlaintext
    # parity tests below to share the helper.
    _strip_parser_trace = staticmethod(_strip_parser_trace)

    def test_dispatch_to_dated_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'lessons.md',
                '## 2026-01-01\n\n'
                '- TRAP (2026-01-01): a long enough trap entry to clear the 20-char floor\n'
                '- PATTERN (2026-01-02): a long enough pattern entry to also pass\n'
            )
            via_auto = auto.parse_auto_outcome(f, 'lessons', {}, Path(tmp)).chunks
            direct = builtin.parse_dated_entries(f, 'lessons', {}, Path(tmp))
        self.assertEqual(self._strip_parser_trace(via_auto), direct)

    def test_dispatch_to_dated_incidents(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'errors.md',
                '## 2026-04-01 - Sample incident\n\n'
                '- **Issue:** The thing broke in production\n'
                '- **Fix:** Added the check\n'
            )
            via_auto = auto.parse_auto_outcome(f, 'errors', {}, Path(tmp)).chunks
            direct = builtin.parse_dated_incidents(f, 'errors', {}, Path(tmp))
        self.assertEqual(self._strip_parser_trace(via_auto), direct)

    def test_localized_date_header_after_iso_entry_is_null_dated_not_misdated(self):
        # A header that leads with a year-like token the ISO grammar cannot read
        # (a localized date) must NOT inherit the prior ISO entry's date, and its
        # bullets must be preserved (NULL-dated), not dropped.
        mixed = (
            '## 2026-05-06 - Request name mismatch alert\n\n'
            '- **Issue:** the name did not match the receiving account.\n'
            '- **Fix:** call the name lookup before submitting.\n\n'
            '## 2026年04月22日 - localized incident\n\n'
            '- **Issue:** OCR failure rate spiked for scanned forms.\n'
            '- **Fix:** roll back the OCR model and add a monitor.\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'mixed.md', mixed)
            chunks = builtin.parse_dated_incidents(f, 'errors', {}, Path(tmp))
        dates = [c.get('date') for c in chunks]
        self.assertEqual(len(chunks), 4)                # every bullet preserved, none dropped
        self.assertEqual(dates.count('2026-05-06'), 2)  # only the ISO entry's bullets carry the date
        self.assertEqual(dates.count(None), 2)          # localized entry NULL-dated, not misdated

    def test_dispatch_to_titled_sections_via_frontmatter(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'adr.md',
                '---\ntitle: Sample ADR\ndate: 2026-04-26\n---\n\n'
                '# ADR Heading\n\n'
                'Preamble long enough to survive the chunk floor.\n\n'
                '## Decision\n\n'
                'Decision body that also survives the chunk floor.\n'
            )
            via_auto = auto.parse_auto_outcome(f, 'decisions', {}, Path(tmp)).chunks
            direct = builtin.parse_titled_sections(f, 'decisions', {}, Path(tmp))
        self.assertEqual(self._strip_parser_trace(via_auto), direct)

    def test_dispatch_to_titled_sections_via_filename_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, '2026-05-13-decision.md',
                '## Section\n\n'
                'Body long enough to survive the 30-char chunk floor by far.\n'
            )
            via_auto = auto.parse_auto_outcome(f, 'decisions', {}, Path(tmp)).chunks
            direct = builtin.parse_titled_sections(f, 'decisions', {}, Path(tmp))
        self.assertEqual(self._strip_parser_trace(via_auto), direct)

    def test_dispatch_to_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'guide.md',
                '# Guide Title\n\n'
                'Intro long enough to survive the chunk floor.\n\n'
                '## Step One\n\n'
                'Detail long enough to survive the chunk floor.\n'
            )
            via_auto = auto.parse_auto_outcome(f, 'docs', {}, Path(tmp)).chunks
            direct = builtin.parse_sections(f, 'docs', {}, Path(tmp))
        self.assertEqual(self._strip_parser_trace(via_auto), direct)

    def test_unknown_falls_back_to_section(self):
        # No H2, no bullets, no frontmatter, no filename date — `unknown`.
        # Section parser produces a single chunk for the whole body.
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'notes.md',
                'A long-form note without any markdown structure that still '
                'survives the 30-char chunk floor easily.\n'
            )
            via_auto = auto.parse_auto_outcome(f, 'docs', {}, Path(tmp)).chunks
            direct = builtin.parse_sections(f, 'docs', {}, Path(tmp))
        self.assertEqual(self._strip_parser_trace(via_auto), direct)

    def test_empty_file_yields_no_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'empty.md', '')
            chunks = auto.parse_auto_outcome(f, 'docs', {}, Path(tmp)).chunks
        self.assertEqual(chunks, [])

    def test_whitespace_only_yields_no_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'ws.md', '   \n\n   \n')
            chunks = auto.parse_auto_outcome(f, 'docs', {}, Path(tmp)).chunks
        self.assertEqual(chunks, [])


class AutoRegistryTests(unittest.TestCase):
    def test_auto_is_registered(self):
        self.assertIn('auto', parsers.names())

    def test_auto_is_callable_via_registry(self):
        fn = parsers.get('auto')
        self.assertIs(fn, auto.parse_auto_outcome)


class JsonlRecordsTests(unittest.TestCase):
    """parse_jsonl_records_outcome: per-record chunking, typed metadata, nested objects."""

    def _write(self, tmp, name, content):
        p = Path(tmp) / name
        p.write_text(content, encoding='utf-8')
        return p

    def test_basic_records_extracted(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'events.jsonl',
                '{"ts": "2026-04-22T14:33:00Z", "service": "queue-monitor", "summary": "Alert spam from noisy threshold"}\n'
                '{"ts": "2026-04-23T09:00:00Z", "service": "job-router", "summary": "Provider returned 503 retried twice"}\n'
            )
            chunks = builtin.parse_jsonl_records_outcome(f, 'events', {}, Path(tmp)).chunks
        self.assertEqual(len(chunks), 2)
        # A timestamp that names its offset keeps its UTC instant on the date field.
        self.assertEqual(chunks[0]['date'], '2026-04-22T14:33:00Z')
        self.assertEqual(chunks[0]['title'], 'Alert spam from noisy threshold')
        # Rendered text uses `key: value` lines, not raw JSON.
        self.assertIn('service: queue-monitor', chunks[0]['content'])
        self.assertNotIn('{"ts"', chunks[0]['content'])

    def test_nested_object_flattened_with_dot_notation(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'inc.jsonl',
                '{"event": "incident", "cause": {"category": "config-drift", "detail": "threshold diverged between stage and prod"}, "impact": {"users": 47, "duration_min": 8}}\n'
            )
            chunks = builtin.parse_jsonl_records_outcome(f, 'inc', {}, Path(tmp)).chunks
        self.assertEqual(len(chunks), 1)
        c = chunks[0]['content']
        self.assertIn('cause.category: config-drift', c)
        self.assertIn('cause.detail: threshold diverged', c)
        self.assertIn('impact.users: 47', c)
        self.assertIn('impact.duration_min: 8', c)

    def test_list_values_indexed(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'tags.jsonl',
                '{"summary": "Decision record with multiple alternatives rejected for cause", "alternatives_rejected": ["Wise-first", "Round-robin", "Manual routing"]}\n'
            )
            chunks = builtin.parse_jsonl_records_outcome(f, 'adr', {}, Path(tmp)).chunks
        c = chunks[0]['content']
        self.assertIn('alternatives_rejected[0]: Wise-first', c)
        self.assertIn('alternatives_rejected[1]: Round-robin', c)
        self.assertIn('alternatives_rejected[2]: Manual routing', c)

    def test_typed_metadata_severity_wins_over_category(self):
        # _JSONL_TYPE_KEYS order = (type, severity, category, ...). The first
        # present key wins: severity beats category here.
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'find.jsonl',
                '{"finding_id": "AUDIT-2026-Q2-017", "category": "tenant-isolation", "severity": "medium", "title": "Missing tenant_id predicate in query"}\n'
            )
            chunks = builtin.parse_jsonl_records_outcome(f, 'audit', {}, Path(tmp)).chunks
        self.assertEqual(chunks[0]['type'], 'medium')
        self.assertEqual(chunks[0]['title'], 'Missing tenant_id predicate in query')

    def test_malformed_lines_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'bad.jsonl',
                '{"valid": true, "summary": "First valid record with enough text to clear floor"}\n'
                '{bad-json-here\n'
                '\n'
                '"just-a-string"\n'
                '{"valid": true, "summary": "Third valid record with enough text to clear floor"}\n'
            )
            chunks = builtin.parse_jsonl_records_outcome(f, 's', {}, Path(tmp)).chunks
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]['title'], 'First valid record with enough text to clear floor')
        self.assertEqual(chunks[1]['title'], 'Third valid record with enough text to clear floor')

    def test_short_record_keeps_its_record_identity(self):
        # Structured records do not inherit the prose section floor: dropping
        # a valid row would erase both its content and its source-row identity.
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 's.jsonl', '{"x": 1}\n')
            chunks = builtin.parse_jsonl_records_outcome(f, 's', {}, Path(tmp)).chunks
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]['content'], 'x: 1')
        self.assertEqual(chunks[0]['section_path'], 'record_1')

    def test_iso_timestamp_keeps_its_fractional_utc_instant(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 't.jsonl',
                '{"created_at": "2026-05-13T12:30:45.123Z", "summary": "Record with a full ISO timestamp"}\n'
            )
            chunks = builtin.parse_jsonl_records_outcome(f, 's', {}, Path(tmp)).chunks
        self.assertEqual(chunks[0]['date'], '2026-05-13T12:30:45.123000Z')

    def test_section_path_indexes_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'multi.jsonl',
                '{"summary": "first record long enough for floor"}\n'
                '{"summary": "second record long enough for floor"}\n'
                '{"summary": "third record long enough for floor"}\n'
            )
            chunks = builtin.parse_jsonl_records_outcome(f, 's', {}, Path(tmp)).chunks
        paths = [c['section_path'] for c in chunks]
        self.assertEqual(paths, ['record_1', 'record_2', 'record_3'])


class CsvRecordsTests(unittest.TestCase):
    """parse_csv_records_outcome: strict tabular parsing with header context."""

    def _write(self, tmp, name, content):
        p = Path(tmp) / name
        p.write_text(content, encoding='utf-8')
        return p

    def test_rows_keep_column_names_and_quoted_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(
                tmp,
                'assets.csv',
                'asset_id,location,status,detail\n'
                'A-17,"North yard, bay 2",open,"Seal inspection is overdue"\n'
                'A-18,South yard,closed,"Replacement completed and verified"\n',
            )
            chunks = builtin.parse_csv_records_outcome(f, 'assets', {}, Path(tmp)).chunks
        self.assertEqual(len(chunks), 1)
        self.assertIn('asset_id: A-17', chunks[0]['content'])
        self.assertIn('location: North yard, bay 2', chunks[0]['content'])
        self.assertEqual(chunks[0]['section_path'], 'rows_1_2')

    def test_row_group_limit_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(
                tmp,
                'records.csv',
                'id,summary\n'
                '1,First record contains enough descriptive material\n'
                '2,Second record contains enough descriptive material\n',
            )
            options = {'csv_rows_per_chunk': 1}
            first = builtin.parse_csv_records_outcome(f, 'records', options, Path(tmp)).chunks
            second = builtin.parse_csv_records_outcome(f, 'records', options, Path(tmp)).chunks
        self.assertEqual(first, second)
        self.assertEqual([chunk['section_path'] for chunk in first], ['rows_1_1', 'rows_2_2'])

    def test_inconsistent_rows_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(
                tmp,
                'broken.csv',
                'id,name,status\n1,one,open\n2,two\n',
            )
            chunks = builtin.parse_csv_records_outcome(f, 'records', {}, Path(tmp)).chunks
        self.assertEqual(chunks, [])


class JsonDocumentTests(unittest.TestCase):
    """parse_json_document_outcome: deterministic JSON-pointer record units."""

    def _write(self, tmp, name, content):
        p = Path(tmp) / name
        p.write_text(content, encoding='utf-8')
        return p

    def test_small_object_is_one_pointer_root_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(
                tmp,
                'catalog.json',
                '{"name":"Orion catalog","owner":{"team":"field systems"},'
                '"status":"active","summary":"Tracks deployed sensor packages"}',
            )
            chunks = builtin.parse_json_document_outcome(f, 'catalog', {}, Path(tmp)).chunks
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]['section_path'], 'json /')
        self.assertIn('/owner/team: field systems', chunks[0]['content'])
        self.assertEqual(chunks[0]['title'], 'Orion catalog')

    def test_top_level_array_is_split_into_record_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(
                tmp,
                'tickets.json',
                '[{"id":1,"summary":"First customer issue with enough detail"},'
                '{"id":2,"summary":"Second customer issue with enough detail"}]',
            )
            chunks = builtin.parse_json_document_outcome(f, 'tickets', {}, Path(tmp)).chunks
        self.assertEqual(len(chunks), 2)
        self.assertEqual([chunk['section_path'] for chunk in chunks], ['json /0', 'json /1'])
        self.assertIn('/0/summary: First customer issue', chunks[0]['content'])

    def test_malformed_and_scalar_documents_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            malformed = self._write(tmp, 'bad.json', '{not-json')
            scalar = self._write(tmp, 'scalar.json', '"not a document collection"')
            self.assertEqual(
                builtin.parse_json_document_outcome(malformed, 'json', {}, Path(tmp)).chunks,
                [],
            )
            self.assertEqual(
                builtin.parse_json_document_outcome(scalar, 'json', {}, Path(tmp)).chunks,
                [],
            )


class PlaintextBlocksTests(unittest.TestCase):
    """parse_plaintext_blocks: fixed-size + overlap, filename metadata."""

    def _write(self, tmp, name, content):
        p = Path(tmp) / name
        p.write_text(content, encoding='utf-8')
        return p

    def test_short_file_single_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'notes.txt',
                'A short note that survives the 30-char floor easily.\n'
            )
            chunks = builtin.parse_plaintext_blocks(f, 'notes', {}, Path(tmp))
        self.assertEqual(len(chunks), 1)
        # Single-block files carry no `block N/M` section_path suffix.
        self.assertIsNone(chunks[0].get('section_path'))

    def test_long_file_multiple_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            paragraph = 'This is a sentence repeated to fill out a paragraph. ' * 30
            body = '\n\n'.join([paragraph] * 10)  # ~16K chars total
            f = self._write(tmp, 'long.txt', body)
            chunks = builtin.parse_plaintext_blocks(f, 'docs', {}, Path(tmp))
        self.assertGreater(len(chunks), 1)
        # Every multi-block chunk has a `block N/M` section_path.
        for c in chunks:
            self.assertIn('block ', c.get('section_path', ''))

    def test_filename_date_extracted(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, '2026-04-22-postmortem.txt',
                'Postmortem notes that survive the chunk floor.\n'
            )
            chunks = builtin.parse_plaintext_blocks(f, 'postmortems', {}, Path(tmp))
        self.assertEqual(chunks[0]['date'], '2026-04-22')

    def test_title_from_stem_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'my-note.txt',
                'A note that survives the chunk floor easily by a wide margin.\n'
            )
            chunks = builtin.parse_plaintext_blocks(f, 'notes', {}, Path(tmp))
        self.assertEqual(chunks[0]['title'], 'my-note')

    def test_title_disabled_via_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'my-note.txt',
                'A note that survives the chunk floor easily by a wide margin.\n'
            )
            chunks = builtin.parse_plaintext_blocks(
                f, 'notes', {'title_from_filename': False}, Path(tmp),
            )
        self.assertNotIn('title', chunks[0])

    def test_empty_file_no_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'empty.txt', '')
            chunks = builtin.parse_plaintext_blocks(f, 'notes', {}, Path(tmp))
        self.assertEqual(chunks, [])


class ShapeDetectorExtensionTests(unittest.TestCase):
    """detect_shape dispatches non-markdown shapes by file extension."""

    def _detect(self, name, content=''):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / name
            p.write_text(content, encoding='utf-8')
            return auto.detect_shape(p, content).shape

    def test_jsonl_extension(self):
        self.assertEqual(self._detect('events.jsonl', '{}\n'), 'jsonl_records')

    def test_ndjson_extension(self):
        self.assertEqual(self._detect('stream.ndjson', '{}\n'), 'jsonl_records')

    def test_txt_extension(self):
        self.assertEqual(self._detect('notes.txt', 'some text'), 'plaintext_blocks')

    def test_csv_extension(self):
        self.assertEqual(self._detect('records.csv', 'id,name\n1,one\n'), 'csv_records')

    def test_json_extension(self):
        self.assertEqual(self._detect('records.json', '{}'), 'json_document')

    def test_extension_wins_over_content_signals(self):
        # A `.txt` file containing what LOOKS like markdown should still
        # route to plaintext_blocks because the user's file extension is
        # an authoritative shape signal — content-based detection is for
        # `.md` files where the user has not declared a parser.
        c = '## H2 Header\n\nBody text.\n'
        self.assertEqual(self._detect('notes.txt', c), 'plaintext_blocks')


class JsonlPlaintextDispatchTests(unittest.TestCase):
    """parse_auto_outcome routes .jsonl / .ndjson / .txt to the matching parser.

    Same parity-modulo-`parser_trace` contract as ParseAutoDispatchTests.
    """

    _strip_parser_trace = staticmethod(_strip_parser_trace)

    def _write(self, tmp, name, content):
        p = Path(tmp) / name
        p.write_text(content, encoding='utf-8')
        return p

    def test_dispatch_to_jsonl_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'events.jsonl',
                '{"date": "2026-04-22", "summary": "first record long enough for floor"}\n'
                '{"date": "2026-04-23", "summary": "second record long enough for floor"}\n'
            )
            via_auto = auto.parse_auto_outcome(f, 'events', {}, Path(tmp)).chunks
            direct = builtin.parse_jsonl_records_outcome(f, 'events', {}, Path(tmp)).chunks
        self.assertEqual(self._strip_parser_trace(via_auto), direct)

    def test_dispatch_to_plaintext_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'note.txt',
                'A plain-text note that survives the chunk floor easily.\n'
            )
            via_auto = auto.parse_auto_outcome(f, 'notes', {}, Path(tmp)).chunks
            direct = builtin.parse_plaintext_blocks(f, 'notes', {}, Path(tmp))
        self.assertEqual(self._strip_parser_trace(via_auto), direct)

    def test_ndjson_routes_to_jsonl_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp, 'stream.ndjson',
                '{"summary": "valid record with enough text to clear the chunk floor"}\n'
            )
            via_auto = auto.parse_auto_outcome(f, 'stream', {}, Path(tmp)).chunks
            direct = builtin.parse_jsonl_records_outcome(f, 'stream', {}, Path(tmp)).chunks
        self.assertEqual(self._strip_parser_trace(via_auto), direct)

    def test_dispatch_to_csv_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(
                tmp,
                'records.csv',
                'id,summary\n1,First record has enough useful descriptive text\n',
            )
            via_auto = auto.parse_auto_outcome(f, 'records', {}, Path(tmp)).chunks
            direct = builtin.parse_csv_records_outcome(f, 'records', {}, Path(tmp)).chunks
        self.assertEqual(self._strip_parser_trace(via_auto), direct)

    def test_dispatch_to_json_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(
                tmp,
                'records.json',
                '{"summary":"One ordinary JSON document with useful descriptive text"}',
            )
            via_auto = auto.parse_auto_outcome(f, 'records', {}, Path(tmp)).chunks
            direct = builtin.parse_json_document_outcome(f, 'records', {}, Path(tmp)).chunks
        self.assertEqual(self._strip_parser_trace(via_auto), direct)


class ShapeVerdictContractTests(unittest.TestCase):
    """Shape-detection verdict: detect_shape returns a ShapeVerdict; parse_auto_outcome
    stamps it into parser_trace and fail-loud-dispatches an ABSTAIN file to the
    safe-superset.
    """

    def _write(self, tmp, name, content):
        p = Path(tmp) / name
        p.write_text(content, encoding='utf-8')
        return p

    def test_detect_returns_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, 'doc.md', '# Title\n\n## H2\nbody text here\n')
            v = auto.detect_shape(p, p.read_text(encoding='utf-8'))
        self.assertIsInstance(v, auto.ShapeVerdict)
        self.assertEqual(v.shape, 'sections')
        self.assertEqual(v.band, 'CONFIDENT')
        self.assertTrue(any(e.startswith('h2') for e in v.evidence))

    def test_scorer_populates_score_and_margin(self):
        # The weighted scorer reports a numeric score + top-2 relative margin;
        # a single-signal file has no positive runner-up.
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, 'doc.md', '## H2\nbody long enough to be a real section\n')
            v = auto.detect_shape(p, p.read_text(encoding='utf-8'))
        self.assertEqual(v.shape, 'sections')
        self.assertIsNotNone(v.score)
        self.assertGreater(v.score, 0.0)
        self.assertIsNotNone(v.margin)
        self.assertIsNone(v.runner_up)

    def test_abstain_on_no_signal(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, 'plain.md',
                            'Just a paragraph of prose with no headers, no '
                            'bullets, and no frontmatter at all.\n')
            v = auto.detect_shape(p, p.read_text(encoding='utf-8'))
        self.assertEqual(v.shape, 'unknown')
        self.assertEqual(v.band, 'ABSTAIN')
        self.assertEqual(v.evidence, ('no_shape_signal',))

    def test_parse_auto_stamps_band_in_parser_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, 'doc.md',
                            '# Title\n\n## Overview\nA reasonably long overview '
                            'paragraph describing the section so it clears the '
                            'chunk floor.\n')
            chunks = auto.parse_auto_outcome(p, 'docs', {}, Path(tmp)).chunks
        self.assertTrue(chunks)
        trace = chunks[0]['metadata']['parser_trace']
        self.assertEqual(trace['band'], 'CONFIDENT')
        self.assertEqual(trace['base_shape'], 'sections')
        self.assertTrue(any(e.startswith('h2') for e in trace['evidence']))

    def test_abstain_file_dispatches_to_safe_superset_nonempty(self):
        # The fail-loud path: an ABSTAIN file is still chunked (safe-superset
        # sections), never dropped, and parser_trace records the abstain.
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, 'plain.md',
                            'Just a paragraph of prose with no headers, no '
                            'bullets, and no frontmatter at all.\n')
            chunks = auto.parse_auto_outcome(p, 'docs', {}, Path(tmp)).chunks
            direct = builtin.parse_sections(p, 'docs', {}, Path(tmp))
        self.assertTrue(chunks)  # not dropped
        trace = chunks[0]['metadata']['parser_trace']
        self.assertEqual(trace['band'], 'ABSTAIN')
        self.assertEqual(trace['base_shape'], 'unknown')
        # Still byte-equivalent to the safe-superset extractor (modulo trace).
        self.assertEqual(_strip_parser_trace(chunks), direct)


if __name__ == '__main__':
    unittest.main()
