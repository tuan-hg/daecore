"""Cross-parser ChunkDict contract — holds for every built-in extractor.

The per-parser suites in test_parsers.py / test_parser_auto.py pin each
extractor's SPECIFIC fields (type/title/date/section_path) on happy paths. This
suite pins the UNIVERSAL contract that `storage.index.chunk_projection.insert_chunk` depends on,
across the whole built-in extractor family at once:

  - every chunk is a dict with `source`, `source_path`, `content`;
  - `source` is exactly the requested source_name (no extractor rewrites it);
  - `source_path` is a repo-relative POSIX path (== parsers.relpath(file));
  - `content` is a non-empty string;
  - optional typed fields, when present, are str-or-None;
  - parsing is deterministic (same file → identical chunks);
  - a valid representative input yields at least one chunk (guards an extractor
    silently degrading to []).

Post-cutover: only 'auto' is registered in the parsers registry; the named
extractors (parse_dated_entries, parse_dated_incidents, parse_sections,
parse_titled_sections, parse_jsonl_records, parse_csv_records,
parse_json_document, parse_plaintext_blocks) are
auto's internal dispatch targets. This suite calls them directly.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import parsers  # noqa: E402
from daecore.parsers import builtin  # noqa: E402

# shape_name -> (extractor_fn, filename, file body). Each body is the minimal
# representative input that clears the extractor's own content floors.
_REPRESENTATIVE_INPUTS: dict[str, tuple] = {
    'dated_entries': (
        builtin.parse_dated_entries,
        'lessons.md',
        '## 2026-01-01\n\n'
        '- TRAP (2026-01-01): a trap entry long enough to clear the twenty char floor\n'
        '- PATTERN (2026-01-02): a pattern entry that also clears the content floor\n',
    ),
    'dated_incidents': (
        builtin.parse_dated_incidents,
        'errors.md',
        '## 2026-04-01 - Sample incident\n\n'
        '- **Issue:** the service failed in production and data was lost\n'
        '- **Fix:** added the missing null check plus a regression test\n',
    ),
    'sections': (
        builtin.parse_sections,
        'guide.md',
        '# Guide Title\n\n'
        'Intro paragraph that is at least thirty characters long for sure.\n\n'
        '## First Step\n\n'
        'Detailed instructions for the first step that survive the floor.\n',
    ),
    'titled_sections': (
        builtin.parse_titled_sections,
        '2026-04-26-sample.md',
        '---\ntitle: Sample ADR\ndate: 2026-04-26\n---\n\n'
        '# ADR Heading\n\n'
        'Preamble that is long enough to survive the chunking floor here.\n\n'
        '## Context\n\n'
        'Context body that should become its own chunk in the output.\n',
    ),
    'jsonl_records': (
        builtin.parse_jsonl_records,
        'records.jsonl',
        '{"issue": "the service failed in production and caused substantial data loss", '
        '"date": "2026-01-01"}\n',
    ),
    'csv_records': (
        builtin.parse_csv_records,
        'records.csv',
        'id,issue,date\n1,the service failed in production and data was lost,2026-01-01\n',
    ),
    'json_document': (
        builtin.parse_json_document,
        'records.json',
        '{"issue": "the service failed in production and caused substantial data loss", '
        '"date": "2026-01-01"}\n',
    ),
    'plaintext_blocks': (
        builtin.parse_plaintext_blocks,
        'notes.txt',
        'This is a plaintext note long enough to exceed the thirty character floor easily.\n',
    ),
}


@pytest.mark.contract
class BuiltinParserChunkContractTests(unittest.TestCase):
    def _run(self, shape_name: str, extractor_fn, filename: str, body: str):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            path = repo / filename
            path.write_text(body, encoding='utf-8')
            chunks = extractor_fn(path, shape_name, {}, repo)
            expected_rel = parsers.relpath(path, repo)
        return chunks, expected_rel

    def test_every_chunk_satisfies_the_universal_contract(self) -> None:
        for shape_name, (extractor_fn, filename, body) in _REPRESENTATIVE_INPUTS.items():
            with self.subTest(parser=shape_name):
                chunks, expected_rel = self._run(shape_name, extractor_fn, filename, body)
                self.assertTrue(chunks, f'{shape_name} produced no chunks for valid input')
                for chunk in chunks:
                    self.assertIsInstance(chunk, dict)
                    self.assertEqual(chunk['source'], shape_name)
                    self.assertEqual(chunk['source_path'], expected_rel)
                    self.assertNotIn('\\', chunk['source_path'])
                    self.assertFalse(Path(chunk['source_path']).is_absolute())
                    self.assertIsInstance(chunk['content'], str)
                    self.assertTrue(chunk['content'].strip())
                    for opt in ('date', 'title', 'type', 'section_path'):
                        if opt in chunk and chunk[opt] is not None:
                            self.assertIsInstance(chunk[opt], str)

    def test_parsing_is_deterministic(self) -> None:
        for shape_name, (extractor_fn, filename, body) in _REPRESENTATIVE_INPUTS.items():
            with self.subTest(parser=shape_name):
                first, _ = self._run(shape_name, extractor_fn, filename, body)
                second, _ = self._run(shape_name, extractor_fn, filename, body)
                self.assertEqual(first, second)

    def test_auto_is_the_sole_registered_name(self) -> None:
        # Post-cutover: only 'auto' is registered in the parsers registry.
        # Named extractors are auto's internal dispatch targets, not user-facing
        # registry entries. Verify that no leaf extractor is accidentally re-exposed.
        registered = set(parsers.names())
        self.assertEqual(registered, {'auto'},
            f'expected only "auto" in registry, found: {registered - {"auto"}}')
        # And auto is callable.
        self.assertIsNotNone(parsers.get('auto'))


if __name__ == '__main__':
    unittest.main()
