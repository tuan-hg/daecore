"""Edits to one workspace's section of ``daecore.toml`` that leave every other byte of the file as it is.

A TOML library counts the comment above the next section as part of the one before it, so a table added through one
lands between that comment and its section. These edits insert text at a place found in the lines instead. What the
result means is proven where it is saved (``settings_writes``).
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from daecore.workspace.intake_settings import EVIDENCE_HINT, heading, toml_string

_ANY_HEADER = re.compile(r'[ \t]*\[')
_ARRAY_PART = re.compile(r'"(?:\\.|[^"\\\n])*"|\'[^\'\n]*\'|#[^\n]*|[\],]|\s+')


class SectionNotEditable(ValueError):
    """The section is written in a form these edits do not know, so a person has to change it."""


@dataclass(frozen=True)
class _Section:
    """Where one workspace's tables stand in the file. ``tables`` holds each header's line and what it opens."""

    lines: list[str]
    tables: tuple[tuple[int, str], ...]

    @classmethod
    def find(cls, text: str, workspace_id: str) -> _Section:
        key = re.escape(workspace_id)
        header = re.compile(rf'[ \t]*\[\[?[ \t]*workspace[ \t]*\.[ \t]*(?:"{key}"|\'{key}\'|{key})[ \t]*'
                            r'(?:\.[ \t]*([A-Za-z]+)[^\]]*)?\]')
        lines = text.split('\n')
        tables = tuple((number, match.group(1) or '') for number, line in enumerate(lines) if (match := header.match(line)))
        if not tables:
            raise SectionNotEditable('its section was not found')
        return cls(lines, tables)

    def offset(self, line: int) -> int:
        return sum(len(text) + 1 for text in self.lines[:line])

    def end(self) -> int:
        """The line after the section's last setting. A comment that stands on the next section belongs to that one."""
        last = self.tables[-1][0]
        stop = next((number for number in range(last + 1, len(self.lines)) if _ANY_HEADER.match(self.lines[number])),
                    None)
        if stop is None:
            stop = len(self.lines)
        else:
            while self.lines[stop - 1].lstrip().startswith('#'):
                stop -= 1
        while stop > last + 1 and not self.lines[stop - 1].strip():
            stop -= 1
        return stop


def _insert(text: str, *insertions: tuple[int, str]) -> str:
    for position, added in sorted(insertions, reverse=True):
        text = text[:position] + added + text[position:]
    return text


def _line_end(text: str) -> str:
    return '\r\n' if '\r\n' in text else '\n'


def _with_block(text: str, workspace_id: str, block: Sequence[str]) -> str:
    """The file with a table after the section's last setting, one blank line apart."""
    section, ending = _Section.find(text, workspace_id), _line_end(text)
    line = section.end()
    added = ''.join(f'{part}{ending}' for part in ('', *block))
    if line >= len(section.lines):  # The file's last line has no line end of its own.
        return text + ending + added
    return _insert(text, (section.offset(line), added))


def with_ignore_lines(text: str, workspace_id: str, lines: Sequence[str]) -> str:
    """The file with ``lines`` after the workspace's own ignore patterns, in the order given."""
    section, ending = _Section.find(text, workspace_id), _line_end(text)
    written = [f'    {toml_string(line)},' for line in lines]
    table = next((number for number, name in section.tables if name == 'ignore'), None)
    if table is None:
        return _with_block(text, workspace_id, [f'[workspace."{workspace_id}".ignore]', 'patterns = [', *written, ']'])
    start = section.offset(table + 1)
    stop = next((n for n in range(table + 1, len(section.lines)) if _ANY_HEADER.match(section.lines[n])), None)
    region = text[start:section.offset(stop) if stop is not None else len(text)]
    opened = re.search(r'(?m)^[ \t]*patterns[ \t]*=[ \t]*\[', region)
    if opened is None:
        return _insert(text, (start, ''.join(f'{part}{ending}' for part in ('patterns = [', *written, ']'))))
    return _in_array(text, start + opened.end(), [toml_string(line) for line in lines], ending)


def _in_array(text: str, start: int, items: Sequence[str], ending: str) -> str:
    """The file with ``items`` at the end of the string array that opens before ``start``."""
    position, last, comma = start, None, True
    while True:
        part = _ARRAY_PART.match(text, position)
        if part is None:
            raise SectionNotEditable('its ignore patterns are not a plain list of strings')
        token = part.group()
        if token == ']':
            break
        if token[0] in '"\'':
            last, comma = part.end(), False
        elif token == ',':
            comma = True
        position = part.end()
    line_start = text.rfind('\n', 0, position) + 1
    if line_start > start and not text[line_start:position].strip():
        # The closing bracket has its own line, so each new pattern gets one above it.
        indent = '    '
        if last is not None:
            own = text[text.rfind('\n', 0, last) + 1:last]
            indent = own[:len(own) - len(own.lstrip())] or indent
        rows = ''.join(f'{indent}{item},{ending}' for item in items)
        return _insert(text, (line_start, rows), *([] if comma or last is None else [(last, ',')]))
    if last is None:
        return _insert(text, (start, ', '.join(items)))
    return _insert(text, (last, ''.join(f', {item}' for item in items)))


def source_block(workspace_id: str, name: str, path: str, files: Sequence[str]) -> list[str]:
    """The table that declares one source."""
    block = [f'[[workspace."{workspace_id}".sources]]', f'name = {toml_string(name)}', f'path = {toml_string(path)}']
    return [*block, f"files = [{', '.join(map(toml_string, files))}]"] if files else block


def with_source(text: str, workspace_id: str, name: str, path: str, files: Sequence[str]) -> str:
    """The file with one more declared source, after those the workspace has."""
    return _with_block(text, workspace_id, source_block(workspace_id, name, path, files))


def with_heading(text: str, before, after, registry) -> str:
    """The file with the comment above the section naming the workspace's new folder.

    Only the two lines ``add`` writes are renewed, and only while the first still names the old name or folder:
    anything else there is a person's own text.
    """
    section = _Section.find(text, before.workspace_id)
    line = next((number for number, name in section.tables if not name), None)
    if line is None or line < 2:
        return text
    label, hint = (section.lines[number].rstrip('\r') for number in (line - 2, line - 1))
    name, dash, folder = label.removeprefix('# ').partition(' — ')
    old = heading(before, registry)[0].removeprefix('# ').partition(' — ')
    if not (dash and hint.startswith(EVIDENCE_HINT) and (name == old[0] or folder == old[2])):
        return text
    lines = list(section.lines)
    for number, new in zip((line - 2, line - 1), heading(after, registry), strict=True):
        lines[number] = new + ('\r' if lines[number].endswith('\r') else '')
    return '\n'.join(lines)


__all__ = ['SectionNotEditable', 'source_block', 'with_heading', 'with_ignore_lines', 'with_source']
