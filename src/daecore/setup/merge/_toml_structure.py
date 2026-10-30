"""TOML lexical structure and sentinel-owned block spans; no editing."""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass

from daecore.sentinel.marker import parse_marker
from daecore.sentinel.ownership import parse_ownership_line

_OWNERSHIP_COMMENT_RE = re.compile(r'^\s*#\s*_daecore_owned:')


TEMPLATE_MARKER_RE = re.compile(
    r'^\s*#\s*daecore-setup-template:\s*(?P<body>.+?)\s*$'
)


@dataclass(frozen=True)
class SentinelBlock:
    """One owned block: sentinel comment + its table + body, plus boundary indices."""

    sentinel: str
    start_line: int  # inclusive — the `_daecore_owned:` line
    end_line: int    # exclusive — first line NOT in the block
    text: str        # the full block as a single string, ending in `\n`


def physical_lines(text: str) -> list[str]:
    """The physical lines of LF-normalised text, each keeping its LF.

    ``str.splitlines`` also breaks at characters TOML allows inside a string
    (U+0085, U+2028, U+2029), which would expose string content as lines.
    """
    lines = [line + '\n' for line in text.split('\n')]
    if lines[-1] == '\n':
        lines.pop()
    else:
        lines[-1] = lines[-1][:-1]
    return lines


def value_lines(lines: list[str]) -> frozenset[int]:
    """Indices of lines that continue a value rather than start a statement.

    Such a line begins inside a multi-line string or inside an array or
    inline table opened on an earlier line, so it is never a table header,
    ownership comment or template marker, whatever its text. Strings and
    comments are skipped while counting brackets.
    """
    continued: set[int] = set()
    scanner = _ValueScanner()
    for index, line in enumerate(lines):
        if scanner.string is not None or scanner.depth:
            continued.add(index)
        scanner.scan_line(line)
    return frozenset(continued)


class _ValueScanner:
    def __init__(self):
        self.depth = 0
        self.string = None

    def scan_line(self, line):
        position, size = 0, len(line)
        while position < size:
            if self.string is not None:
                position = self._continue_string(line, position, size)
                continue
            char = line[position]
            if char == '#':
                break
            if line.startswith(('"""', "'''"), position):
                self.string = line[position:position + 3]
                position += 3
            elif char == '"':
                position += 1
                position = self._finish_basic_string(line, position, size)
            elif char == "'":
                end = line.find("'", position + 1)
                position = size if end < 0 else end + 1
            else:
                if char in '[{':
                    self.depth += 1
                elif char in ']}' and self.depth:
                    self.depth -= 1
                position += 1

    def _continue_string(self, line, position, size):
        if self.string == '"""' and line[position] == '\\':
            position += 2  # An escape, including an escaped quote.
        elif line.startswith(self.string, position):
            # Up to two quotes before the closing delimiter belong to
            # the string, so the whole run of quotes ends it.
            while position < size and line[position] == self.string[0]:
                position += 1
            self.string = None
        else:
            position += 1
        return position

    def _finish_basic_string(self, line, position, size):
        while position < size and line[position] not in '"\n':
            position += 2 if line[position] == '\\' else 1
        position += 1
        return position


def parse_header(line: str) -> tuple[tuple[str, ...], bool] | None:
    """The key path a table header line opens, and whether it opens an array
    table; None for any other line. Parsing the line, rather than matching
    brackets, reads quoted keys, spacing and dots the way the host does."""
    stripped = line.strip()
    if not stripped.startswith('['):
        return None
    path = toml_header_path(stripped)
    return None if path is None else (path, stripped.startswith('[['))


def headers(text: str) -> list[tuple[int, tuple[str, ...], bool]]:
    """Every table header in `text` as (line index, key path, is array)."""
    lines = physical_lines(text)
    values = value_lines(lines)
    found = []
    for index, line in enumerate(lines):
        header = None if index in values else parse_header(line)
        if header is not None:
            found.append((index, *header))
    return found


def parse_sentinel(line: str) -> str | None:
    """The `<key>@<version>` a well-formed ownership comment names, else None."""
    ownership = parse_ownership_line(line.rstrip('\n'), comment_prefix='#')
    return None if ownership is None else f'{ownership[0]}@{ownership[1]}'


def scan_sentinel_blocks(text: str) -> list[SentinelBlock]:
    """Return every `# _daecore_owned: ...` block in file order.

    An ordinary block is its ownership comment, its one table and that
    table's keys: as in TOML, the table runs past blank lines to the next
    table header or ownership comment. A table a host or user adds right
    after it, child or not, stays theirs, and no key of the owned table is
    left behind to join the table before it on removal. An owned array
    element also owns its child tables until the next sentinel or
    sibling/non-child table. Trailing blank/comment lines stay outside
    ownership so a following user group keeps its preface, except that an
    ordinary table keeps the comments attached to its last line. A line that
    continues a value belongs to the block it is in.
    """
    lines = physical_lines(text)
    values = value_lines(lines)
    scanner = _BlockScanner(lines, values)
    blocks: list[SentinelBlock] = []
    i = 0
    while i < len(lines):
        sentinel = None if i in values else parse_sentinel(lines[i])
        if sentinel is None:
            i += 1
            continue
        start = i
        j, owned_table, owned_array_path = scanner.extent(i)
        end = scanner.trim(start, j, owned_table, owned_array_path)
        block_text = ''.join(lines[start:end])
        if not block_text.endswith('\n'):
            block_text += '\n'
        blocks.append(
            SentinelBlock(
                sentinel=sentinel,
                start_line=start,
                end_line=end,
                text=block_text,
            )
        )
        i = j
    return blocks

class _BlockScanner:
    def __init__(self, lines, values):
        self.lines = lines
        self.values = values

    def extent(self, start):
        j = start + 1
        owned_table = False
        owned_array_path: tuple[str, ...] | None = None
        while j < len(self.lines):
            if j in self.values:
                j += 1
                continue
            if not self.lines[j].strip() and not owned_table:
                break  # an ownership comment that no table follows owns nothing more
            if _OWNERSHIP_COMMENT_RE.match(self.lines[j]):
                break  # next ownership comment, well-formed or not
            header = parse_header(self.lines[j])
            if header is not None:
                path, is_array = header
                if owned_array_path is not None:
                    if not (len(path) > len(owned_array_path) and path[:len(owned_array_path)] == owned_array_path):
                        break  # next sibling or non-child table
                elif owned_table:
                    break  # an ordinary block holds one table
                else:
                    owned_table = True
                    if is_array:
                        owned_array_path = path
            j += 1
        return j, owned_table, owned_array_path

    def trim(self, start, j, owned_table, owned_array_path):
        end = j
        while owned_table and end > start + 1 and end - 1 not in self.values and (
            not self.lines[end - 1].strip() or self.lines[end - 1].lstrip().startswith('#')
        ):
            end -= 1
        if owned_array_path is None:
            # Comments on the lines right after an ordinary table's last statement
            # stay with it up to the first blank, as they always have, so an
            # unchanged block keeps the owned-content hash recorded at install.
            while end < j and self.lines[end].strip():
                end += 1
        return end


def toml_header_path(line: str) -> tuple[str, ...] | None:
    """Compare array ownership by TOML keys, including quoted keys and dots."""
    if not line.lstrip().startswith('['):
        return None
    try:
        node = tomllib.loads(line)
    except tomllib.TOMLDecodeError:
        return None
    path: list[str] = []
    while isinstance(node, dict) and len(node) == 1:
        key, node = next(iter(node.items()))
        path.append(key)
        if isinstance(node, list) and len(node) == 1:
            node = node[0]
    return tuple(path) if path and node == {} else None


def scan_template_marker(text: str):
    lines = physical_lines(text)
    index = find_template_marker_line(lines)
    if index is None:
        return None
    return parse_marker(TEMPLATE_MARKER_RE.match(lines[index].rstrip('\n')).group('body'))


def table_span(lines: list[str], start: int, values: frozenset[int]) -> tuple[int, int]:
    """One table's header and body: up to the next table header or ownership
    comment, less the blank and comment lines that end it, since those preface
    whatever follows."""
    end = start + 1
    while end < len(lines) and (end in values or not (
        parse_header(lines[end]) is not None or _OWNERSHIP_COMMENT_RE.match(lines[end])
    )):
        end += 1
    while end > start + 1 and end - 1 not in values and (
        not lines[end - 1].strip() or lines[end - 1].lstrip().startswith('#')
    ):
        end -= 1
    return start, end


def find_template_marker_line(lines: list[str]) -> int | None:
    values = value_lines(lines)
    for idx, raw in enumerate(lines):
        if idx not in values and TEMPLATE_MARKER_RE.match(raw.rstrip('\n')):
            return idx
    return None
