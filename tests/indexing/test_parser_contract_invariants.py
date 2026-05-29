"""Cross-parser ChunkDict contract — holds for every built-in parser.

The per-parser suites in test_parsers.py / test_parser_auto.py pin each
parser's SPECIFIC fields (type/title/date/section_path) on happy paths. This
suite pins the UNIVERSAL contract that `storage.insert_chunk` depends on,
across the whole built-in parser family at once:

  - every chunk is a dict with `source`, `source_path`, `content`;
  - `source` is exactly the requested source_name (no parser rewrites it);
  - `source_path` is a repo-relative POSIX path (== parsers.relpath(file));
  - `content` is a non-empty string;
  - optional typed fields, when present, are str-or-None;
  - parsing is deterministic (same file → identical chunks);
  - a valid representative input yields at least one chunk (guards a parser
    silently degrading to []).

A new built-in parser added without a representative input here fails
`test_every_registered_builtin_is_exercised`, so the contract can't quietly
skip a parser.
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
from daecore.parsers import builtin as _builtin  # noqa: E402,F401  (import-side registration)

# canonical parser name -> (filename, file body). Each body is the minimal
# representative input that clears the parser's own content floors.
_REPRESENTATIVE_INPUTS: dict[str, tuple[str, str]] = {
    'bullet_lessons': (
        'lessons.md',
        '## 2026-01-01\n\n'
        '- TRAP (2026-01-01): a trap entry long enough to clear the twenty char floor\n'
        '- PATTERN (2026-01-02): a pattern entry that also clears the content floor\n',
    ),
    'bullet_errors': (
        'errors.md',
        '## 2026-04-01 - Sample incident\n\n'
        '- **Issue:** the thing broke in production and we lost data\n'
        '- **Fix:** added the missing null check plus a regression test\n',
    ),
    'sections': (
        'guide.md',
        '# Guide Title\n\n'
        'Intro paragraph that is at least thirty characters long for sure.\n\n'
        '## First Step\n\n'
        'Detailed instructions for the first step that survive the floor.\n',
    ),
    'titled_sections': (
        '2026-04-26-sample.md',
        '---\ntitle: Sample ADR\ndate: 2026-04-26\n---\n\n'
        '# ADR Heading\n\n'
        'Preamble that is long enough to survive the chunking floor here.\n\n'
        '## Context\n\n'
        'Context body that should become its own chunk in the output.\n',
    ),
    'jsonl_records': (
        'records.jsonl',
        '{"issue": "the thing broke in production and we lost a lot of data", '
        '"date": "2026-01-01"}\n',
    ),
    'plaintext_blocks': (
        'notes.txt',
        'This is a plaintext note long enough to exceed the thirty character floor easily.\n',
    ),
}


@pytest.mark.contract
class BuiltinParserChunkContractTests(unittest.TestCase):
    def _run(self, name: str, filename: str, body: str):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            path = repo / filename
            path.write_text(body, encoding='utf-8')
            parser = parsers.get(name)
            chunks = parser(path, name, {}, repo)
            expected_rel = parsers.relpath(path, repo)
        return chunks, expected_rel

    def test_every_chunk_satisfies_the_universal_contract(self) -> None:
        for name, (filename, body) in _REPRESENTATIVE_INPUTS.items():
            with self.subTest(parser=name):
                chunks, expected_rel = self._run(name, filename, body)
                self.assertTrue(chunks, f'{name} produced no chunks for valid input')
                for chunk in chunks:
                    self.assertIsInstance(chunk, dict)
                    self.assertEqual(chunk['source'], name)
                    self.assertEqual(chunk['source_path'], expected_rel)
                    self.assertNotIn('\\', chunk['source_path'])
                    self.assertFalse(Path(chunk['source_path']).is_absolute())
                    self.assertIsInstance(chunk['content'], str)
                    self.assertTrue(chunk['content'].strip())
                    for opt in ('date', 'title', 'type', 'section_path'):
                        if opt in chunk and chunk[opt] is not None:
                            self.assertIsInstance(chunk[opt], str)

    def test_parsing_is_deterministic(self) -> None:
        for name, (filename, body) in _REPRESENTATIVE_INPUTS.items():
            with self.subTest(parser=name):
                first, _ = self._run(name, filename, body)
                second, _ = self._run(name, filename, body)
                self.assertEqual(first, second)

    def test_every_registered_builtin_is_exercised(self) -> None:
        # Guards against a new built-in parser slipping in without a contract
        # input. Deduplicate by the parser FUNCTION, not its name: several
        # parsers register under aliases (e.g. "dated_entries"/"bullet_lessons"
        # resolve to the same callable). `auto` is the universal dispatcher
        # (covered in test_parser_auto.py), not a leaf extractor, so its
        # function is excluded.
        auto_fn = parsers.get('auto')
        registered_fns = {parsers.get(n) for n in parsers.names()} - {auto_fn}
        covered_fns = {parsers.get(n) for n in _REPRESENTATIVE_INPUTS}
        missing = registered_fns - covered_fns
        self.assertEqual(
            missing, set(),
            f'built-in parser functions with no contract input here: {missing}',
        )


if __name__ == '__main__':
    unittest.main()
