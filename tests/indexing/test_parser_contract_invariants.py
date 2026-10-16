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
parse_titled_sections, parse_jsonl_records_outcome, parse_csv_records_outcome,
parse_json_document_outcome, parse_plaintext_blocks) are
auto's internal dispatch targets. This suite calls them directly.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore import parsers
from daecore.parsers import builtin


def _chunks_of(outcome_parser):
    """Adapt an outcome extractor to the chunk-list calls this table makes."""
    return lambda *args: outcome_parser(*args).chunks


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
        _chunks_of(builtin.parse_jsonl_records_outcome),
        'records.jsonl',
        '{"issue": "the service failed in production and caused substantial data loss", '
        '"date": "2026-01-01"}\n',
    ),
    'csv_records': (
        _chunks_of(builtin.parse_csv_records_outcome),
        'records.csv',
        'id,issue,date\n1,the service failed in production and data was lost,2026-01-01\n',
    ),
    'json_document': (
        _chunks_of(builtin.parse_json_document_outcome),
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
class BuiltinParserChunkContractTests:
    def _run(self, repo: Path, shape_name: str, extractor_fn, filename: str, body: str):
        repo.mkdir()
        path = repo / filename
        path.write_text(body, encoding='utf-8')
        chunks = extractor_fn(path, shape_name, {}, repo)
        return chunks, parsers.relpath(path, repo)

    def test_every_chunk_satisfies_the_universal_contract(self, subtests, tmp_path) -> None:
        for shape_name, (extractor_fn, filename, body) in _REPRESENTATIVE_INPUTS.items():
            with subtests.test(parser=shape_name):
                chunks, expected_rel = self._run(tmp_path / shape_name, shape_name, extractor_fn, filename, body)
                assert chunks, f'{shape_name} produced no chunks for valid input'
                for chunk in chunks:
                    assert isinstance(chunk, dict)
                    assert chunk['source'] == shape_name
                    assert chunk['source_path'] == expected_rel
                    assert '\\' not in chunk['source_path']
                    assert not Path(chunk['source_path']).is_absolute()
                    assert isinstance(chunk['content'], str)
                    assert chunk['content'].strip()
                    for opt in ('date', 'title', 'type', 'section_path'):
                        if opt in chunk and chunk[opt] is not None:
                            assert isinstance(chunk[opt], str)

    def test_parsing_is_deterministic(self, subtests, tmp_path) -> None:
        for shape_name, (extractor_fn, filename, body) in _REPRESENTATIVE_INPUTS.items():
            with subtests.test(parser=shape_name):
                # Two separate folders: the result must not depend on where the file lives.
                first, _ = self._run(tmp_path / f'{shape_name}-1', shape_name, extractor_fn, filename, body)
                second, _ = self._run(tmp_path / f'{shape_name}-2', shape_name, extractor_fn, filename, body)
                assert first == second

    def test_auto_is_the_sole_registered_name(self) -> None:
        # Post-cutover: only 'auto' is registered in the parsers registry.
        # Named extractors are auto's internal dispatch targets, not user-facing
        # registry entries. Verify that no leaf extractor is accidentally re-exposed.
        registered = set(parsers.names())
        assert registered == {'auto'}, f'expected only "auto" in registry, found: {registered - {"auto"}}'
        # And auto is callable.
        assert parsers.get('auto') is not None
