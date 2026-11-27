"""Recognize written headings and literal blocks without expanding directives or macros."""
from __future__ import annotations

import re
import string
import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from daecore.documents._reader_metadata import reader_metadata
from daecore.documents.links import prose_links
from daecore.documents.model import DocumentUnit, ReaderLink, ReaderResult, SourceLocation
from daecore.documents.ranges import DocumentText, TextRange
from daecore.documents.sections import sections_from_headings


@dataclass(frozen=True, slots=True)
class _Block:
    kind: Literal['heading', 'paragraph', 'code']
    first: int
    end: int
    title: str = ''
    level: int | None = None


def _paragraphs(lines, first, end):
    while first < end:
        if not lines[first].strip():
            first += 1
            continue
        last = first + 1
        while last < end and lines[last].strip():
            last += 1
        yield _Block('paragraph', first, last)
        first = last


def _nonblank_end(lines, first):
    end = first
    while end < len(lines) and lines[end].strip():
        end += 1
    return end


def _adornment(line):
    mark = line.rstrip()
    return mark if mark and mark[0] in string.punctuation and mark.count(mark[0]) == len(mark) else ''


def _title_width(title):
    title = title.rstrip().expandtabs()
    if title.isascii():
        return len(title)
    return sum(2 if unicodedata.east_asian_width(c) in ('W', 'F') else 1 for c in title
               if unicodedata.category(c) not in ('Mn', 'Me'))


def _indent(line):
    white = line[:len(line) - len(line.lstrip(' \t'))]
    return len(white.expandtabs())


def _indented_end(lines, first, base_indent):
    """Internal blank lines belong to the block. Blanks after its last content do not."""
    end = first
    for i in range(first, len(lines)):
        if lines[i].strip():
            if _indent(lines[i]) <= base_indent:
                break
            end = i + 1
    return end


_RST_CODE = re.compile(r'\s*\.\.[ \t]+(?:code|code-block|sourcecode|parsed-literal)::(?:[ \t]|$)', re.I)


def _rst(lines) -> Iterator[_Block]:
    styles = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if _RST_CODE.match(line):
            end = _indented_end(lines, i + 1, _indent(line))
            yield _Block('code', i, end)
            i = end
            continue
        if (line.rstrip().endswith('::') and not line.lstrip().startswith(('.. ', '..\t'))
                and i + 1 < len(lines) and not lines[i + 1].strip()):
            first = i + 2
            while first < len(lines) and not lines[first].strip():
                first += 1
            end = _indented_end(lines, first, _indent(line))
            if first < len(lines) and lines[first][0] in string.punctuation:
                quote = lines[first][0]
                while end < len(lines) and lines[end].startswith(quote):
                    end += 1
            if end > first:
                yield _Block('code', first, end)
                i = end
                continue
        if line.startswith('>>> '):
            end = _nonblank_end(lines, i)
            yield _Block('code', i, end)
            i = end
            continue

        over = _adornment(line)
        title_line = i + int(bool(over))
        if title_line + 1 < len(lines):
            title = lines[title_line]
            under = _adornment(lines[title_line + 1])
            if (under and title.strip() and not _adornment(title)
                    and (over == under if over else not _indent(title))
                    and len(under) >= _title_width(title)):
                level = styles.setdefault((bool(over), under[0]), len(styles) + 1)
                end = title_line + 2
                yield _Block('heading', i, end, title.strip(), level)
                i = end
                continue
            if over and under and title.strip() and not _adornment(title):
                # A broken pair cannot donate its closing line to a different heading style.
                i = title_line + 2
                continue
        i += 1


_ADOC_DELIMITER = re.compile(r'(-{4,}|\.{4,}|={4,}|/{4,}|\+{4,})[ \t]*|(`{3,})[^`]*')
_ADOC_STYLE = re.compile(r'\[(?:source|listing|literal|example)(?:[,\s][^\]]*)?\][ \t]*')
_ORG_BEGIN = re.compile(r'[ \t]*#\+begin_(src|example|export)(?:[ \t]|$)', re.I)
_ORG_FIXED = re.compile(r'[ \t]*:(?:[ \t]|$)')


def _delimited_end(lines, first, close, *, org=False):
    for i in range(first + 1, len(lines)):
        candidate = lines[i].strip().lower() if org else lines[i].rstrip()
        if candidate == close:
            return i + 1
    return len(lines)


def _org_code_end(lines, i):
    if match := _ORG_BEGIN.match(lines[i]):
        return _delimited_end(lines, i, '#+end_' + match[1].lower(), org=True)
    if _ORG_FIXED.match(lines[i]):
        end = i + 1
        while end < len(lines) and _ORG_FIXED.match(lines[end]):
            end += 1
        return end
    return None


def _adoc_code_end(lines, i, paragraph_start):
    line = lines[i]
    if match := _ADOC_DELIMITER.fullmatch(line):
        return _delimited_end(lines, i, match[1] or match[2])
    styled = i > 0 and _ADOC_STYLE.fullmatch(lines[i - 1])
    if styled and line.rstrip() == '--':
        return _delimited_end(lines, i, '--')
    if line.strip() and (styled or (paragraph_start and line.startswith((' ', '\t')))):
        end = i + 1
        while end < len(lines) and lines[end].strip():
            if _ADOC_DELIMITER.fullmatch(lines[end]):
                break
            end += 1
        return end
    return None


def _prefixed(lines, *, org) -> Iterator[_Block]:
    mark = '*' if org else '='
    i = 0
    paragraph_start = True
    while i < len(lines):
        line = lines[i]
        end = _org_code_end(lines, i) if org else _adoc_code_end(lines, i, paragraph_start)
        if end is not None:
            yield _Block('code', i, end)
            paragraph_start = True
            i = end
            continue
        level = len(line) - len(line.lstrip(mark))
        if level and line[level:level + 1] == ' ' and (title := line[level:].strip()):
            yield _Block('heading', i, i + 1, title, level)
            paragraph_start = True
        else:
            paragraph_start = not line.strip()
        i += 1


def read_markup(raw: bytes, filename: str | Path, options: Mapping[str, object] | None = None) -> ReaderResult:
    """Read captured RST, AsciiDoc or Org bytes. The filename supplies the syntax and metadata fallbacks."""
    path = Path(filename)
    suffix = path.suffix.lower()
    if suffix not in {'.rst', '.adoc', '.org'}:
        raise ValueError(f'unsupported text markup suffix: {suffix}')
    document = DocumentText.from_bytes(raw)
    lines = document.text.split('\n')
    if not lines[-1]:
        lines.pop()  # An LF terminates the previous line.
    structural = _rst(lines) if suffix == '.rst' else _prefixed(lines, org=suffix == '.org')

    def blocks():
        first = 0
        for block in structural:
            yield from _paragraphs(lines, first, block.first)
            yield block
            first = block.end
        yield from _paragraphs(lines, first, len(lines))

    units = []
    headings = []
    line_char = document.positions.line_char
    for block in blocks():
        span = TextRange('document', line_char(block.first), line_char(block.end))
        units.append(DocumentUnit(block.kind, span, SourceLocation((block.first, block.end)), block.level))
        if block.level is not None:
            headings.append((span, block.title, block.level))
    sections = sections_from_headings(headings, len(document.text))
    excluded = ((u.span.start, u.span.end) for u in units if u.kind == 'code')
    links = tuple(ReaderLink.from_written(link, document.positions)
                  for link in prose_links(document.positions, excluded=excluded))
    title, lead, day = reader_metadata({}, options or {}, path.stem, sections)
    return ReaderResult(document, 'text', tuple(units), sections, links, disposition='parsed' if units else 'empty',
                        title=title, lead=lead, date=day)
