"""The section walker records the frame it prepends to a passage, and nothing else.

Recall shows a file's title, description and heading lines once; that needs
each passage to say exactly how much of its text is that frame. The length is
recorded where the frame is built, never re-derived by matching text.
"""
from __future__ import annotations

from pathlib import Path

from daecore.parsers import parse_sections


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    return path


def _frames(chunks) -> list[str]:
    return [chunk['content'][:chunk['header_length']] for chunk in chunks]


def test_a_section_passage_records_its_title_and_heading_lines(tmp_path) -> None:
    path = _write(tmp_path, 'guide.md', '# Guide 🧭\n\nIntro words here.\n\n## Setup\n\nGuide 🧭 explains how to run it once today.\n')
    chunks = parse_sections(path, 'docs', {}, tmp_path)

    assert _frames(chunks) == ['Guide 🧭\n\n', 'Guide 🧭\n\n## Setup\n\n']
    assert chunks[1]['content'][chunks[1]['header_length']:] == 'Guide 🧭 explains how to run it once today.'


def test_an_oversized_frame_keeps_its_boundary_when_split_with_the_body(tmp_path) -> None:
    title = 'T' * 5990
    path = _write(tmp_path, 'wide.md', f'# {title}\n\n## Section\n\n' + 'Body words. ' * 40 + '\n')
    chunks = parse_sections(path, 'docs', {}, tmp_path)

    assert chunks and all(0 <= chunk['header_length'] <= len(chunk['content']) for chunk in chunks)
    sections = [chunk for chunk in chunks if (chunk['section_path'] or '').startswith('## Section')]
    assert len(sections) > 1
    assert ''.join(chunk['content'][chunk['header_length']:] for chunk in sections) == ('Body words. ' * 40).rstrip()
    assert all(chunk['header_length'] > 0 for chunk in sections)
