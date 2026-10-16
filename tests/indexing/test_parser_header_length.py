"""Parsers record the frame they prepend to a passage, and nothing else.

Recall shows a file's title, description and heading lines once; that needs
each passage to say exactly how much of its text is that frame. The length is
recorded where the frame is built, never re-derived by matching text.
"""
from __future__ import annotations

from pathlib import Path

from daecore.parsers import builtin
from daecore.parsers.auto import parse_auto_outcome


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    return path


def _frames(chunks) -> list[str]:
    return [chunk['content'][:chunk['header_length']] for chunk in chunks]


def test_a_section_passage_records_its_title_and_heading_lines(tmp_path) -> None:
    path = _write(tmp_path, 'guide.md', '# Guide 🧭\n\nIntro words here.\n\n## Setup\n\nGuide 🧭 explains how to run it once today.\n')
    chunks = builtin.parse_sections(path, 'docs', {}, tmp_path)

    assert _frames(chunks) == ['Guide 🧭\n\n', 'Guide 🧭\n\n## Setup\n\n']
    assert chunks[1]['content'][chunks[1]['header_length']:] == 'Guide 🧭 explains how to run it once today.'


def test_a_native_memory_lead_counts_as_the_frame(tmp_path) -> None:
    path = _write(
        tmp_path,
        'note.md',
        '---\nname: Build note\ndescription: How builds run\n---\n\n'
        '## Steps\n\nThe build runs in three stages every night.\n',
    )
    chunks = builtin.parse_titled_sections(
        path, 'native', {'title_field': 'name', 'lead_field': 'description',
                         'chunking': 'paragraph'}, tmp_path,
    )

    assert _frames(chunks) == ['Build note — How builds run\n\n## Steps\n\n']


def test_an_oversized_frame_keeps_its_boundary_when_split_with_the_body(tmp_path) -> None:
    title = 'T' * 5990
    path = _write(tmp_path, 'wide.md', f'# {title}\n\n## Section\n\n' + 'Body words. ' * 40 + '\n')
    chunks = builtin.parse_sections(path, 'docs', {}, tmp_path)

    assert chunks and all(0 <= chunk['header_length'] <= len(chunk['content']) for chunk in chunks)
    sections = [chunk for chunk in chunks if (chunk['section_path'] or '').startswith('## Section')]
    assert len(sections) > 1
    assert ''.join(chunk['content'][chunk['header_length']:] for chunk in sections) == ('Body words. ' * 40).rstrip()
    assert all(chunk['header_length'] > 0 for chunk in sections)


def test_an_incident_bullet_records_its_entry_title_line(tmp_path) -> None:
    path = _write(
        tmp_path,
        'incidents.md',
        '## 2026-09-01 - Outage\n- **Issue:** The daemon stalled under load.\n'
        '- **Fix:** Bounded the queue.\n',
    )
    chunks = builtin.parse_dated_incidents(path, 'docs', {}, tmp_path)

    assert _frames(chunks) == ['Outage\n', 'Outage\n']
    assert chunks[0]['content'][chunks[0]['header_length']:] == '**Issue:** The daemon stalled under load.'


def test_only_the_first_part_of_a_cut_incident_keeps_its_title_line(tmp_path) -> None:
    body = 'Long reasoning sentence about the failure. ' * 200
    path = _write(tmp_path, 'incidents.md', f'## 2026-09-01 - Outage\n- **Issue:** {body}\n')
    chunks = builtin.parse_dated_incidents(path, 'docs', {}, tmp_path)

    assert len(chunks) > 1
    assert chunks[0]['header_length'] == len('Outage\n')
    assert all(chunk['header_length'] == 0 for chunk in chunks[1:])


def test_plain_text_and_record_passages_carry_no_frame(tmp_path) -> None:
    text = _write(tmp_path, 'notes.txt', 'Plain notes with enough words to index.\n')
    records = _write(tmp_path, 'rows.jsonl', '{"title": "t", "body": "Some record words."}\n')

    for path in (text, records):
        chunks = parse_auto_outcome(path, 'docs', {}, tmp_path).chunks
        assert chunks and all(chunk.get('header_length', 0) == 0 for chunk in chunks)
