"""The chunk contract of the section walker.

The walker's own suite pins its specific fields on happy paths. This suite pins the contract
`storage.index.chunk_projection.insert_chunk` depends on:

  - every chunk is a dict with `source`, `source_path`, `content`;
  - `source` is exactly the requested source_name;
  - `source_path` is a repo-relative POSIX path (== parsers.relpath(file));
  - `content` is a non-empty string;
  - optional typed fields, when present, are str-or-None;
  - cutting is deterministic (same text → identical chunks);
  - a valid representative input yields at least one chunk.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore import parsers

# name -> (cutter, filename, text). The text clears the walker's own content floors.
_REPRESENTATIVE_INPUTS: dict[str, tuple] = {
    'sections': (
        parsers.parse_sections,
        'guide.md',
        '# Guide Title\n\n'
        'Intro paragraph that is at least thirty characters long for sure.\n\n'
        '## First Step\n\n'
        'Detailed instructions for the first step that survive the floor.\n',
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
                    for opt in ('title', 'section_path'):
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
        registered = set(parsers.names())
        assert registered == {'auto'}, f'expected only "auto" in registry, found: {registered - {"auto"}}'
        # And auto is callable.
        assert parsers.get('auto') is not None
