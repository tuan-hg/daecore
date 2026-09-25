"""Native memory files chunk on paragraph boundaries and open with their lead."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.chunking.structural import MAX_SECTION_CHARS, TextPart
from daecore.memory.native_import.mapping import NATIVE_PARSER_OPTIONS
from daecore.parsers.auto import parse_auto
from daecore.parsers.builtin import _pack_paragraphs


@pytest.mark.parametrize(('frame', 'expected'), [(9, 7), (0, 0), (None, None), (False, None), (99, None), ('9', None)])
def test_native_mapping_adjusts_real_boundaries_and_rejects_invalid_ones(tmp_path, monkeypatch, frame, expected):
    from daecore.memory.native_import.mapping import _parse_native_chunks

    raw = ' \nTitle\n\nBody  '
    digest = hashlib.sha256(raw.encode()).hexdigest()
    monkeypatch.setattr('daecore.parsers.auto.parse_auto_outcome', lambda *_: SimpleNamespace(
        input_content_hash=digest, chunks=[{'content': raw, 'header_length': frame}],
    ))
    source = SimpleNamespace(provenance='native', path=tmp_path)
    item = SimpleNamespace(path=tmp_path / 'note.md')
    if expected is None:
        with pytest.raises(ValueError, match='header length'):
            _parse_native_chunks(source, item, raw, content_hash='sha256:' + digest)
    else:
        [chunk] = _parse_native_chunks(source, item, raw, content_hash='sha256:' + digest)
        assert chunk.content == 'Title\n\nBody'
        assert chunk.header_length == expected

_FRONTMATTER = (
    '---\n'
    'name: retrieval-trace\n'
    'description: "Where the recall path was traced and what it found"\n'
    'metadata:\n'
    '  type: project\n'
    '---\n\n'
)


def _paragraph(index: int, width: int = 900) -> str:
    sentence = f'Paragraph {index:02d} records one durable finding about the trace. '
    body = (sentence * (width // len(sentence) + 1))[:width]
    return body.rsplit(' ', 1)[0] + '.'


def _write_memory_file(root: Path, paragraphs: int = 20) -> Path:
    path = root / 'project_retrieval_trace.md'
    body = '\n\n'.join(_paragraph(index) for index in range(paragraphs))
    path.write_text(_FRONTMATTER + '# Recall-path trace\n\n' + body, encoding='utf-8')
    return path


def test_pack_paragraphs_never_starts_a_part_mid_paragraph() -> None:
    paragraphs = [_paragraph(index, 700) for index in range(12)]
    body = '\n\n'.join(paragraphs)
    parts = [part.text for part in _pack_paragraphs(TextPart(body), 2_000)]
    assert len(parts) > 1
    assert all(len(part) <= 2_000 for part in parts)
    starts = {paragraph[:40] for paragraph in paragraphs}
    for part in parts:
        assert part[:40] in starts, part[:60]
    assert '\n\n'.join(parts).split('\n\n') == paragraphs


def test_pack_paragraphs_returns_a_fitting_body_untouched() -> None:
    body = 'one short paragraph.\n\nand another.'
    assert _pack_paragraphs(TextPart(body), 2_000) == [TextPart(body)]


def test_pack_paragraphs_keeps_a_fenced_block_whole() -> None:
    """A blank line inside a code fence separates no paragraphs: the block
    travels in one part with balanced fences, and the parts around it still
    start at paragraphs."""
    fence = '```python\n' + '\n\n'.join(
        f'def f{index}():\n    return {index}' for index in range(12)
    ) + '\n```'
    intro = ('Intro sentence about the fence. ' * 6).strip()
    outro = ('Outro sentence after the fence. ' * 6).strip()
    body = f'{intro}\n\n{fence}\n\n{outro}'
    parts = [part.text for part in _pack_paragraphs(TextPart(body), len(fence) + 20)]
    assert len(parts) == 3
    assert parts[1] == fence
    assert all(part.count('```') % 2 == 0 for part in parts)


def test_pack_paragraphs_keeps_indentation_when_a_code_paragraph_opens_a_part() -> None:
    body = 'A' * 100 + '\n\n    indented = True\n    return indented'
    assert [part.text for part in _pack_paragraphs(TextPart(body), 110)] == [
        'A' * 100, '    indented = True\n    return indented',
    ]


def test_pack_paragraphs_frames_a_fence_longer_than_the_budget() -> None:
    """Only a single block above the budget reaches the structural splitter,
    which closes and reopens the fence in every bounded part."""
    fence = '```text\n' + '\n\n'.join(
        f'line {index} ' + 'x' * 60 for index in range(60)
    ) + '\n```'
    parts = [part.text for part in _pack_paragraphs(TextPart('lead paragraph.\n\n' + fence), 1_000)]
    assert len(parts) > 2
    assert all(len(part) <= 1_000 for part in parts)
    assert all(part.count('```') % 2 == 0 for part in parts[1:])


def test_native_chunks_open_with_title_and_description_and_start_at_paragraphs(
    tmp_path,
) -> None:
    path = _write_memory_file(tmp_path)
    chunks = parse_auto(path, 'imported:claude-code', dict(NATIVE_PARSER_OPTIONS), tmp_path)

    assert len(chunks) > 1
    lead = 'Recall-path trace — Where the recall path was traced and what it found'
    for chunk in chunks:
        content = chunk['content']
        assert content.startswith(lead), content[:120]
        assert len(content) <= MAX_SECTION_CHARS
        # The chunk title stays the plain document title for browse displays.
        assert chunk.get('title') == 'Recall-path trace'
        body = content[len(lead):].lstrip('\n')
        assert body.startswith('Paragraph '), body[:60]
        # The head the lead summarizes is not repeated inside the body.
        assert 'name: retrieval-trace' not in content
        assert '# Recall-path trace' not in content


def test_frontmatter_lead_ignores_block_scalars_and_empty_values() -> None:
    """A folded or literal description carries its text on later lines, and an
    empty value must not capture the next frontmatter line as the lead."""
    from daecore.parsers.builtin import _frontmatter_field

    assert _frontmatter_field(
        '---\ndescription: >\n  folded text\n---\n# T\n', 'description',
    ) is None
    assert _frontmatter_field(
        '---\ndescription: |-\n  literal text\n---\n# T\n', 'description',
    ) is None
    assert _frontmatter_field(
        '---\ndescription:\ntitle: N\n---\n# T\n', 'description',
    ) is None
    assert _frontmatter_field(
        '---\ndescription: "quoted value"\n---\n# T\n', 'description',
    ) == 'quoted value'
    assert _frontmatter_field(
        '---\ndescription = "toml value"\n---\n# T\n', 'description',
    ) == 'toml value'


def test_head_stripping_never_leaves_a_file_with_zero_chunks(tmp_path) -> None:
    """Recover short facts without losing the formerly emitted head fallback,
    and bound the output even when the title consumes the whole envelope."""
    from daecore.memory.native_import.mapping import NATIVE_PARSER_OPTIONS
    from daecore.parsers.builtin import MAX_SECTION_CHARS, parse_sections

    tiny = tmp_path / 'tiny.md'
    tiny.write_text(
        '---\ndescription: a tiny note\nretries: 3\n---\n# Notes\n\n## A\n\ntiny\n',
        encoding='utf-8',
    )
    chunks = parse_sections(tiny, 'src', NATIVE_PARSER_OPTIONS, tmp_path)
    assert [chunk['content'] for chunk in chunks] == [
        'Notes — a tiny note\n\n---\ndescription: a tiny note\nretries: 3\n---\n# Notes',
        'Notes — a tiny note\n\n## A\n\ntiny',
    ]
    assert [chunk.get('section_path') for chunk in chunks] == [None, '## A']

    huge = tmp_path / 'huge.md'
    huge.write_text(
        '# ' + 'T' * 200_000 + '\n\n## Body\n\nshort body line\n',
        encoding='utf-8',
    )
    chunks = parse_sections(huge, 'src', NATIVE_PARSER_OPTIONS, tmp_path)
    assert len(chunks) > 1
    assert all(len(chunk['content']) <= MAX_SECTION_CHARS for chunk in chunks)

    # Even with no body, stripping a giant native title must not send the
    # importer back to its unbounded whole-file fallback.
    huge.write_text('# ' + 'T' * 200_000 + '\n', encoding='utf-8')
    chunks = parse_sections(huge, 'src', NATIVE_PARSER_OPTIONS, tmp_path)
    assert len(chunks) > 1
    assert all(len(chunk['content']) <= MAX_SECTION_CHARS for chunk in chunks)


def test_default_options_keep_the_windowed_geometry(tmp_path) -> None:
    """Corpus documents are untouched: the same file under default options
    still opens with the bare title, keeps its head in the body, and pays no
    description lead."""
    path = _write_memory_file(tmp_path)
    chunks = parse_auto(path, 'docs', {}, tmp_path)
    assert chunks
    lead = 'Recall-path trace — Where the recall path was traced and what it found'
    assert all(chunk['content'].startswith('Recall-path trace\n') for chunk in chunks)
    assert not any(chunk['content'].startswith(lead) for chunk in chunks)
    # The frontmatter block is body text under the default geometry.
    assert 'name: retrieval-trace' in chunks[0]['content']


@pytest.mark.usefixtures('canonical_store_authority')
def test_native_import_persists_short_fact_beside_long_section(tmp_path, monkeypatch):
    from daecore.memory.native_import import (
        discover_native_memory_sources,
        import_native_memory_sources,
    )
    from daecore.memory.store import MemoryStore
    from tests._helpers.native_import import _config, _grant_consent, _wire_home

    fake_home = _wire_home(monkeypatch, tmp_path)
    memory_dir = fake_home / '.codex' / 'memories'
    memory_dir.mkdir(parents=True)
    (memory_dir / 'raw_memories.md').write_text(
        '# Operations\n\n## Retries\n\n3\n\n## Recovery\n\n'
        'Restart after checking the durable job status and recording the failure.\n',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    config = _config(tmp_path)

    report = import_native_memory_sources(config, [source], classifier=None)
    records = MemoryStore(config).list_records(include_inactive=True)

    assert report.records_imported == 2
    assert {record.metadata['_daecore_parser_section_path']: record.content for record in records} == {
        '## Retries': 'Operations\n\n## Retries\n\n3',
        '## Recovery': 'Operations\n\n## Recovery\n\n'
        'Restart after checking the durable job status and recording the failure.',
    }
