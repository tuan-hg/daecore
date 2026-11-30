"""Native memory files are cut along their own headings, between paragraphs, with nothing of the file repeated;
the paragraph packing a project file can ask for keeps its own geometry."""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore import input_budget
from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES
from daecore.memory.records.origin_rights import HEADER_LENGTH_KEY
from daecore.parsers import builtin
from daecore.parsers.auto import parse_auto_outcome
from tests._helpers.chunk_geometry import subword_geometry
from tests._helpers.native_import import _import_native_file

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


def _memory_text(paragraphs: int = 20) -> str:
    return _FRONTMATTER + '# Recall-path trace\n\n' + '\n\n'.join(_paragraph(index) for index in range(paragraphs))


def _write_memory_file(root: Path) -> Path:
    path = root / 'project_retrieval_trace.md'
    path.write_text(_memory_text(), encoding='utf-8')
    return path


def _packed(tmp_path, monkeypatch, body: str, budget: int) -> list[str]:
    """Pack one heading-free note through the paragraph parser at a chosen budget."""
    monkeypatch.setattr(input_budget, 'MAX_SECTION_CHARS', budget)
    path = tmp_path / 'note.md'
    path.write_bytes(body.encode('utf-8'))
    chunks = builtin.parse_sections(
        path, 'docs', {'chunking': 'paragraph', 'doc_title_from_first_h1': False}, tmp_path,
    )
    return [chunk['content'] for chunk in chunks]


def test_pack_paragraphs_never_starts_a_part_mid_paragraph(tmp_path, monkeypatch) -> None:
    paragraphs = [_paragraph(index, 700) for index in range(12)]
    body = '\n\n'.join(paragraphs)
    parts = _packed(tmp_path, monkeypatch, body, 2_000)
    assert len(parts) > 1
    assert max(map(len, parts)) <= 2_000
    starts = {paragraph[:40] for paragraph in paragraphs}
    for part in parts:
        assert part[:40] in starts, part[:60]
    assert '\n\n'.join(parts).split('\n\n') == paragraphs


def test_pack_paragraphs_returns_a_fitting_body_untouched(tmp_path, monkeypatch) -> None:
    body = 'one short paragraph.\n\nand another.'
    assert _packed(tmp_path, monkeypatch, body, 2_000) == [body]


def test_pack_paragraphs_keeps_a_fenced_block_whole(tmp_path, monkeypatch) -> None:
    """A blank line inside a code fence separates no paragraphs: the block
    travels in one part with balanced fences, and the parts around it still
    start at paragraphs."""
    fence = '```python\n' + '\n\n'.join(
        f'def f{index}():\n    return {index}' for index in range(12)
    ) + '\n```'
    intro = ('Intro sentence about the fence. ' * 6).strip()
    outro = ('Outro sentence after the fence. ' * 6).strip()
    body = f'{intro}\n\n{fence}\n\n{outro}'
    parts = _packed(tmp_path, monkeypatch, body, len(fence) + 20)
    assert len(parts) == 3
    assert parts[1] == fence
    assert all(part.count('```') % 2 == 0 for part in parts)


def test_pack_paragraphs_keeps_indentation_when_a_code_paragraph_opens_a_part(
    tmp_path, monkeypatch,
) -> None:
    body = 'A' * 100 + '\n\n    indented = True\n    return indented'
    assert _packed(tmp_path, monkeypatch, body, 110) == [
        'A' * 100, '    indented = True\n    return indented',
    ]


def test_pack_paragraphs_frames_a_fence_longer_than_the_budget(tmp_path, monkeypatch) -> None:
    """Only a single block above the budget reaches the structural splitter,
    which closes and reopens the fence in every bounded part."""
    fence = '```text\n' + '\n\n'.join(
        f'line {index} ' + 'x' * 60 for index in range(60)
    ) + '\n```'
    parts = _packed(tmp_path, monkeypatch, 'lead paragraph.\n\n' + fence, 1_000)
    assert len(parts) > 2
    assert all(len(part) <= 1_000 for part in parts)
    assert all(part.count('```') % 2 == 0 for part in parts[1:])


@pytest.mark.usefixtures('canonical_store_authority')
def test_native_passages_open_with_their_headings_and_start_at_paragraphs(tmp_path, monkeypatch) -> None:
    """A passage opens with the headings above it and then its own words, cut between paragraphs; the file's
    front matter, title and description are the file's, and no passage repeats them."""
    report, records = _import_native_file(tmp_path, monkeypatch, _memory_text())
    geometry = subword_geometry()

    assert report.records_imported == len(records) > 1
    for record in records:
        content = record.content
        assert content.startswith('# Recall-path trace\n\nParagraph '), content[:120]
        assert record.metadata[HEADER_LENGTH_KEY] == len('# Recall-path trace\n\n')
        assert geometry.counter.count_total(content) <= geometry.max_total_tokens
        assert len(content.encode('utf-8')) <= MAX_MEMORY_CONTENT_BYTES
        assert 'name: retrieval-trace' not in content and 'Where the recall path' not in content


@pytest.mark.parametrize(('head', 'lead'), [
    ('---\ndescription: >\n  folded text\n---\n', 'T'),
    ('---\ndescription: |-\n  literal text\n---\n', 'T'),
    # The empty description leaves the frontmatter title as the whole lead.
    ('---\ndescription:\ntitle: N\n---\n', 'N'),
    ('---\ndescription: "quoted value"\n---\n', 'T — quoted value'),
    ('---\ndescription = "toml value"\n---\n', 'T — toml value'),
])
def test_frontmatter_lead_ignores_block_scalars_and_empty_values(tmp_path, head, lead) -> None:
    """A folded or literal description carries its text on later lines, and an
    empty value must not capture the next frontmatter line as the lead."""
    path = tmp_path / 'note.md'
    path.write_bytes(
        (head + '# T\n\nA retained body with more than thirty characters.\n').encode('utf-8'),
    )
    chunks = builtin.parse_sections(
        path, 'docs', {'lead_field': 'description', 'strip_document_head': True}, tmp_path,
    )
    assert chunks and all(chunk['content'].startswith(lead + '\n') for chunk in chunks)


@pytest.mark.usefixtures('canonical_store_authority')
def test_a_short_fact_and_a_giant_heading_both_import_within_bounds(tmp_path, monkeypatch) -> None:
    """A one-word fact is a passage of its own, and a heading too long to frame anything stays text, cut like any
    other long text: no passage passes the size bound."""
    _, tiny = _import_native_file(
        tmp_path / 'tiny', monkeypatch,
        '---\ndescription: a tiny note\nretries: 3\n---\n# Notes\n\n## A\n\ntiny\n',
    )
    assert [(record.metadata.get('_daecore_parser_section_path'), record.content) for record in tiny] == [
        ('# Notes > ## A', '# Notes\n\n## A\n\ntiny'),
    ]

    geometry = subword_geometry()
    _, huge = _import_native_file(
        tmp_path / 'huge', monkeypatch, '# ' + 'T' * 200_000 + '\n\n## Body\n\nshort body line\n',
    )
    assert len(huge) > 1
    assert all(
        geometry.counter.count_total(record.content) <= geometry.max_total_tokens
        and len(record.content.encode('utf-8')) <= MAX_MEMORY_CONTENT_BYTES
        for record in huge
    )
    assert '## Body\n\nshort body line' in [record.content for record in huge]

    _, bodiless = _import_native_file(tmp_path / 'bodiless', monkeypatch, '# ' + 'T' * 200_000 + '\n')
    assert len(bodiless) > 1
    assert all(
        geometry.counter.count_total(record.content) <= geometry.max_total_tokens
        and len(record.content.encode('utf-8')) <= MAX_MEMORY_CONTENT_BYTES
        for record in bodiless
    )


def test_default_options_keep_the_windowed_geometry(tmp_path) -> None:
    """Corpus documents are untouched: the same file under default options
    still opens with the bare title, keeps its head in the body, and pays no
    description lead."""
    path = _write_memory_file(tmp_path)
    chunks = parse_auto_outcome(path, 'docs', {}, tmp_path).chunks
    assert chunks
    lead = 'Recall-path trace — Where the recall path was traced and what it found'
    assert all(chunk['content'].startswith('Recall-path trace\n') for chunk in chunks)
    assert not any(chunk['content'].startswith(lead) for chunk in chunks)
    # The frontmatter block is body text under the default geometry.
    assert 'name: retrieval-trace' in chunks[0]['content']


@pytest.mark.usefixtures('canonical_store_authority')
def test_native_import_persists_short_fact_beside_long_section(tmp_path, monkeypatch):
    report, records = _import_native_file(
        tmp_path, monkeypatch,
        '# Operations\n\n## Retries\n\n3\n\n## Recovery\n\n'
        'Restart after checking the durable job status and recording the failure.\n',
    )

    assert report.records_imported == 2
    assert {record.metadata['_daecore_parser_section_path']: record.content for record in records} == {
        '# Operations > ## Retries': '# Operations\n\n## Retries\n\n3',
        '# Operations > ## Recovery': '# Operations\n\n## Recovery\n\n'
        'Restart after checking the durable job status and recording the failure.',
    }
