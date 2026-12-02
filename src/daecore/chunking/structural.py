"""Pure structural splitting shared by parsers and token-true geometry."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from itertools import accumulate
from operator import attrgetter

from daecore import input_budget
from daecore.input_budget import bounded_parse, charge

SECTION_SPLIT_OVERLAP_CHARS = 200


def validate_header_length(content: str, value: object = 0) -> int:
    """Require an exact character boundary within the text it describes."""
    if type(value) is not int or not 0 <= value <= len(content):
        raise ValueError('chunk header length must be an integer within its content')
    return value


@dataclass(frozen=True)
class TextPart:
    """Split text and its known leading parser frame, in character coordinates.

    Boundaries follow cuts made by the splitter, never a search for header words.
    Added structural markers belong to that frame only while they lead frame text.
    """

    text: str
    header_length: int = 0

    def __post_init__(self):
        charge(allocation=128, objects=1)

    def slice(self, start: int, end: int | None = None) -> TextPart:
        first, last, _ = slice(start, end).indices(len(self.text))
        charge(allocation=max(0, last - first) * 4 + 64)
        text = self.text[start:end]
        return TextPart(text, min(max(self.header_length - start, 0), len(text)))

    def stripped(self, chars: str | None = None) -> TextPart:
        start = len(self.text) - len(self.text.lstrip(chars))
        return self.slice(start, len(self.text.rstrip(chars)))

    def lines(self) -> list[TextPart]:
        _charge_lines(self.text)
        lines = []
        start = 0
        for raw in self.text.splitlines(keepends=True):
            # splitlines knows every supported newline, including Unicode ones.
            lines.append(self.slice(start, start + len(raw.splitlines()[0])))
            start += len(raw)
        return lines

    def framed(self, prefix: str = '', suffix: str = '') -> TextPart:
        charge(allocation=(len(prefix) + len(self.text) + len(suffix)) * 4 + 64)
        text = prefix + self.text + suffix
        header = self.header_length + len(prefix) if self.header_length else 0
        if self.header_length and self.header_length == len(self.text):
            header += len(suffix)
        return TextPart(text, header)

    @staticmethod
    def join(parts: list[TextPart], separator: str) -> TextPart:
        charge(allocation=(sum(len(part.text) for part in parts) + len(separator) * len(parts)) * 4 + 64)
        header = 0
        if any(part.header_length for part in parts):
            for index, part in enumerate(parts):
                header += (len(separator) if index else 0) + part.header_length
                if part.header_length < len(part.text):
                    break
        return TextPart(separator.join(part.text for part in parts), header)


def overlap_for_budget(max_chars: int) -> int:
    """Retain context without letting overlap dominate a small window."""

    if max_chars < 1:
        raise ValueError("character budget must be positive")
    return min(SECTION_SPLIT_OVERLAP_CHARS, max_chars // 4)


# Any Unicode space separates words, as the search index's tokenizer reads them; a no-break space too.
_LAST_SPACE = re.compile(r'.*\s', re.DOTALL)
_SPACE = re.compile(r'\s')
_NOT_SPACE = re.compile(r'\S')


def word_end(text: str, start: int, end: int, *, floor: int = 0) -> int:
    """Where a piece of ``text[start:end]`` may end without cutting a word.

    ``end`` when it already falls between words, else just after the last
    space before it. A word longer than a whole piece is cut wherever the
    piece ends, so ending before it would only add a piece without it: then,
    and when the piece holds no space, ``end``. The piece keeps a word of its
    own past ``floor``, where a header it repeats ends: a cut never leaves it
    only a header or only spaces.
    """
    if end >= len(text) or text[end - 1].isspace() or text[end].isspace():
        return end
    floor = max(start, floor)
    last = _LAST_SPACE.match(text, floor, end)
    if last is None or _NOT_SPACE.search(text, floor, last.end() - 1) is None:
        return end
    cut = last.end()
    # Only as far as needed to tell whether the cut word fits in a piece of its own.
    limit = min(len(text), cut + (end - start) + 1)
    after = _SPACE.search(text, end, limit)
    return cut if (after.start() if after else limit) - cut <= end - start else end


def word_start(text: str, start: int, end: int) -> int:
    """Where a piece beginning at or after ``start`` may begin without cutting a word: ``start`` when a word
    begins there, else just after the next space before ``end``, else ``end``."""
    if start == 0 or text[start - 1].isspace() or text[start].isspace():
        return start
    space = _SPACE.search(text, start, end)
    return space.end() if space else end


def _split_words(value: str, max_chars: int) -> list[str]:
    """Contiguous pieces of at most ``max_chars``, each ending after a space where it holds one.

    Charged as the plain split is, with each cut's look back and look ahead.
    """
    charge(allocation=len(value) * 4 + 96 * ((len(value) + max_chars - 1) // max_chars + 1), work=len(value) * 3)
    pieces, start = [], 0
    while len(value) - start > max_chars:
        end = word_end(value, start, start + max_chars)
        pieces.append(value[start:end])
        start = end
    return [*pieces, value[start:]]


def split_plain_value(value: str, max_chars: int) -> list[str]:
    """Split an opaque scalar without inventing Markdown atomic semantics."""
    if max_chars < 1:
        raise ValueError("scalar split budget must be positive")
    if not value:
        return [""]
    charge(allocation=len(value) * 4 + 96 * ((len(value) + max_chars - 1) // max_chars), work=len(value))
    return [value[start : start + max_chars] for start in range(0, len(value), max_chars)]


# A fenced code block (``` or ~~~, run length ≥ 3) or a contiguous run of
# markdown table rows is ATOMIC: chunking must never cut inside one, or a chunk
# ends mid-code / mid-table and embeds as a corrupt fragment while its partner
# chunk carries a dangling fence or an orphan row with no header.
# Each is applied with ``match``, which anchors at its start position, so a
# scan that resumes inside a line matches there without copying the line. An
# opener is read within one section width, so a recovery that resumes inside a
# long line never reads that line to its end again.
_FENCE_LINE_RE = re.compile(
    r"(?P<container>[ \t]*(?:(?:>[ \t]?)+)?)(?P<marker>`{3,}|~{3,})(?P<rest>.*)$"
)
_FENCE_OPEN_RE = re.compile(r"(?P<container>[ \t]*(?:(?:>[ \t]?)+)?)(?P<marker>`{3,}|~{3,})")
_TABLE_LINE_RE = re.compile(r"[ \t]*\|")
_TABLE_SEPARATOR_CELL_RE = re.compile(r"^:?-+:?$")


@dataclass(frozen=True)
class ContinuationLayout:
    """Preferred ends in a located unit, and the source frame to repeat at a cut."""

    boundaries: tuple[tuple[int, ...], ...]
    header_end: int = 0
    opening: str = ''
    closer: str = ''
    closed: bool = False


def _closes_fence(line: str, marker: str, container_depth: int) -> bool:
    match = _FENCE_LINE_RE.match(line)
    return bool(match and match['marker'].startswith(marker) and not match['rest'].strip()
                and match['container'].count('>') == container_depth)


def continuation_layout(text: str, kind: str, suffix: str, *, cell_ends=(), fence_marker='',
                        body_start: int | None = None) -> ContinuationLayout:
    """Describe cuts for a block already identified by its reader. Offsets are local characters.

    A table's header is every line before the one holding ``body_start``, its first cell below the header row, so a
    Markdown header keeps its separator line; a table with no such cell is all header.
    """
    lines = tuple(m.end() for m in re.finditer('\n', text))
    if kind == 'table':
        header_end = text.rfind('\n', 0, body_start) + 1 if body_start is not None else len(text)
        return ContinuationLayout((lines, tuple(cell_ends)), header_end=header_end)
    if kind != 'code':
        sentences = tuple(m.end() for m in re.finditer(r'[.!?。！？．]+[^\S\n]*', text))
        words = tuple(m.end() for m in re.finditer(r'\s+', text))
        return ContinuationLayout((sentences, lines, words))

    first = text[:lines[0] - 1] if lines else text
    last = text.removesuffix('\n').rsplit('\n', 1)[-1]
    if fence_marker:
        # The reader identified the fence. Only interpret its authored opener
        # line to carry quote prefixes and replace list markers with their indent.
        container, marker, info = first.partition(fence_marker)
        if not marker:
            raise ValueError('reader fence marker is missing from its opener')
        container = re.sub(r'(?:[-+*]|\d+[.)])(?=[ \t])', lambda m: ' ' * len(m[0]), container)
        closer = container + marker
        first = closer + info
        closed = _closes_fence(last, marker, container.count('>'))
    elif suffix == '.org' and (org := re.match(r'([ \t]*)#\+begin_(src|export|example)\b', first, re.I)):
        closer = org[1] + '#+end_' + org[2]
        closed = last.strip().casefold() == closer.strip().casefold()
    elif suffix == '.adoc' and re.fullmatch(r'(?:-{4,}|\.{4,}|={4,}|/{4,}|\+{4,}|--)', first.rstrip()):
        closer = first.rstrip()
        closed = last.rstrip() == closer
    elif suffix == '.adoc' and first.startswith('```'):
        opener = _FENCE_OPEN_RE.match(first)
        closer = opener['container'] + opener['marker']
        closed = _closes_fence(last, opener['marker'], opener['container'].count('>'))
    else:
        return ContinuationLayout((lines,))
    return ContinuationLayout((lines,), opening=first, closer=closer,
                              closed=closed and bool(lines) and lines[0] < len(text))


@dataclass(frozen=True)
class AtomicSpan:
    start: int
    end: int
    kind: str
    marker: str = ""
    opener: str = ""
    container: str = ""
    closed: bool = True


_span_start = attrgetter("start")


def _fence_closers(lines: list[str]) -> dict[tuple[str, int], tuple[list[int], list[int]]]:
    """Lines that could close a fence, by marker character and container depth:
    their indexes, and the longest marker at or after each."""
    closers: dict[tuple[str, int], tuple[list[int], list[int]]] = {}
    for index, line in enumerate(lines):
        m = _FENCE_LINE_RE.match(line)
        if m and not m.group("rest").strip():
            key = (m.group("marker")[0], m.group("container").count(">"))
            indexes, longest = closers.setdefault(key, ([], []))
            indexes.append(index)
            longest.append(len(m.group("marker")))
    for _indexes, longest in closers.values():
        for at in range(len(longest) - 2, -1, -1):
            longest[at] = max(longest[at], longest[at + 1])
    return closers


def _closable(closers: dict[tuple[str, int], tuple[list[int], list[int]]], index: int, opener) -> bool:
    """Whether a line after `index` can close the fence `opener` starts."""
    found = closers.get((opener.group("marker")[0], opener.group("container").count(">")))
    if found is None:
        return False
    indexes, longest = found
    at = bisect.bisect_right(indexes, index)
    return at < len(indexes) and longest[at] >= len(opener.group("marker"))


def _fence_recovery_end(body: str, start: int) -> int:
    """Where an unterminated fence opened at `start` stops: one section width,
    at the last line break inside it when there is one."""
    end = min(len(body), start + input_budget.MAX_SECTION_CHARS)
    if end < len(body):
        newline = max(body.rfind("\n", start, end), body.rfind("\r", start, end))
        if newline >= 0:
            end = newline + 1
    return end


def _content_end(line: str, line_end: int) -> int:
    """Where `line`, ending at `line_end`, stops before its line break."""
    # `splitlines` leaves at most one break at a line's end.
    if line.endswith("\r\n"):
        return line_end - 2
    return line_end - 1 if line.endswith(("\n", "\r")) else line_end


def _charge_lines(body: str):
    count = 1 + sum(body.count(char) for char in '\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029')
    charge(allocation=count * 384 + len(body) * 8, objects=count, work=len(body))


@bounded_parse
def atomic_spans(body: str) -> list[AtomicSpan]:
    """Char spans `[start, end)` of blocks that must not be split across chunks:
    fenced code blocks and valid markdown tables. Non-overlapping, ascending by
    start. EOF closes a table run. An unterminated fence, one no later line can
    close, is recovered after one section-width span: that span is emitted as
    balanced fence content, and scanning resumes after it as if the rest were a
    new document, so later headings and structures remain discoverable instead
    of being hidden by one stray opener. One pass reads every line once.
    """
    _charge_lines(body)
    lines = body.splitlines(keepends=True)
    starts = list(accumulate((len(line) for line in lines), initial=0))
    closers = _fence_closers(lines)
    spans: list[AtomicSpan] = []
    # Every line the scan reads, as (start, end, physical line), for the table
    # pass below; it reads the text of the lines no span covers.
    records: list[tuple[int, int, int]] = []
    fence_start: int | None = None
    fence_marker = ""
    fence_opener = ""
    fence_container = ""
    fence_container_depth = 0
    table_start: int | None = None
    table_rows = 0
    pos = 0
    index = 0

    def close_table(upto: int) -> None:
        nonlocal table_start, table_rows
        if table_start is not None and table_rows >= 2:
            spans.append(AtomicSpan(table_start, upto, "table"))
        table_start = None
        table_rows = 0

    def record_text(record: tuple[int, int, int]) -> str:
        start, end, at = record
        return body[start:_content_end(lines[at], end)]

    while index < len(lines):
        line_end = starts[index + 1]
        records.append((pos, line_end, index))
        if fence_start is not None:
            # A fence spans whole lines after the one that opened it.
            if _closes_fence(lines[index], fence_marker, fence_container_depth):
                spans.append(
                    AtomicSpan(
                        fence_start,
                        line_end,
                        "fence",
                        marker=fence_marker,
                        opener=fence_opener,
                        container=fence_container,
                    )
                )
                fence_start = None
            pos, index = line_end, index + 1
            continue
        # A recovery can resume inside a line: the rest of it is then a line of
        # its own, read in place.
        m = _FENCE_OPEN_RE.match(body, pos, min(line_end, pos + input_budget.MAX_SECTION_CHARS))
        if m:
            close_table(pos)
            opener_end = _content_end(lines[index], line_end)
            if not _closable(closers, index, m):
                recovery_end = _fence_recovery_end(body, pos)
                spans.append(
                    AtomicSpan(
                        pos,
                        recovery_end,
                        "fence",
                        marker=m.group("marker"),
                        # The opener line as far as the span reaches.
                        opener=body[pos:min(opener_end, recovery_end)],
                        container=m.group("container"),
                        closed=False,
                    )
                )
                pos = recovery_end
                index = bisect.bisect_right(starts, recovery_end) - 1
                continue
            fence_start, fence_marker = pos, m.group("marker")
            fence_opener = body[pos:opener_end]
            fence_container = m.group("container")
            fence_container_depth = fence_container.count(">")
        elif _TABLE_LINE_RE.match(body, pos, line_end):
            if table_start is None:
                table_start = pos
                table_rows = 0
            table_rows += 1
        else:
            close_table(pos)
        pos, index = line_end, index + 1

    # A valid table does not need a prose line after it to prove closure.
    close_table(len(body))

    # Leading-pipe tables are handled above for compatibility with existing
    # Markdown-like inputs. GFM also permits a header and delimiter without
    # outer pipes; recognize only the delimiter-backed form so prose using an
    # incidental pipe does not become atomic.
    index = 0
    existing = sorted(spans, key=_span_start)
    while index + 1 < len(records):
        start = records[index][0]
        covered = atomic_at(start, existing)
        if covered is not None:
            while index < len(records) and records[index][0] < covered.end:
                index += 1
            continue
        header = record_text(records[index])
        separator_start, separator_end, _ = records[index + 1]
        if (
            _TABLE_LINE_RE.match(header)
            or not _has_unescaped_pipe(header)
            or atomic_at(separator_start, existing) is not None
            or not _is_table_separator(record_text(records[index + 1]))
        ):
            index += 1
            continue
        table_end = separator_end
        cursor_index = index + 2
        while cursor_index < len(records):
            row_start, row_end, _ = records[cursor_index]
            if atomic_at(row_start, existing) is not None or not _has_unescaped_pipe(
                record_text(records[cursor_index])
            ):
                break
            table_end = row_end
            cursor_index += 1
        # This forward pass resumes after the table, so no later lookup can
        # land inside it: `existing` needs only the first pass's spans.
        spans.append(AtomicSpan(start, table_end, "table"))
        index = cursor_index
    return sorted(spans, key=_span_start)


def atomic_at(idx: int, spans: list[AtomicSpan]) -> AtomicSpan | None:
    """The atomic span containing `idx` (start ≤ idx < end), or None.

    `spans` is ascending and non-overlapping, as `atomic_spans` returns it, so
    only the last span starting at or before `idx` can contain it.
    """
    candidate = bisect.bisect_right(spans, idx, key=_span_start) - 1
    if candidate >= 0 and idx < spans[candidate].end:
        return spans[candidate]
    return None


def _split_labeled_parts(value: TextPart, max_chars: int, label: str, *, words: bool = False) -> list[TextPart]:
    """Contiguous labeled segments of ``value``; with ``words``, each ends after a space where it holds one."""
    if max_chars < len(label) + 16:
        raise ValueError("segment label leaves no content budget")
    total = max(2, (len(value.text) + max_chars - 1) // max_chars)
    for _ in range(12):
        marker = f"{label} segment {total}/{total}"
        content_budget = max_chars - len(marker) - 1
        if content_budget < 1:
            raise ValueError("segment marker leaves no content budget")
        raw_parts = _split_words(value.text, content_budget) if words else split_plain_value(value.text, content_budget)
        # Cuts between words do not shrink as the budget does, so their count can move either way; any count
        # up to the one budgeted for writes a marker no longer than its budget, and the count it settles on only
        # grows, so it converges.
        if len(raw_parts) == total or words and len(raw_parts) < total:
            total = len(raw_parts)
            parts = []
            start = 0
            for index, part in enumerate(raw_parts, start=1):
                parts.append(value.slice(start, start + len(part)).framed(f"{label} segment {index}/{total}\n"))
                start += len(part)
            return parts
        total = max(total, len(raw_parts)) if words else len(raw_parts)
    raise AssertionError("segment count did not converge")


_STRUCTURAL_MARKER_RESERVE = 160


def _marker_reserve(max_chars: int, *, ceiling: int = _STRUCTURAL_MARKER_RESERVE) -> int:
    """Keep legacy geometry at normal widths while fitting compact envelopes."""

    return min(ceiling, max(64, max_chars // 3))


def _is_escaped(text: str, index: int) -> bool:
    slashes = 0
    cursor = index - 1
    while cursor >= 0 and text[cursor] == "\\":
        slashes += 1
        cursor -= 1
    return bool(slashes % 2)


def _has_unescaped_pipe(text: str) -> bool:
    return any(char == "|" and not _is_escaped(text, index) for index, char in enumerate(text))


def _is_table_separator(line: str) -> bool:
    if not _has_unescaped_pipe(line):
        return False
    cells = _markdown_table_cells(line)
    return len(cells) >= 2 and all(
        bool(_TABLE_SEPARATOR_CELL_RE.fullmatch(cell.strip())) for cell in cells
    )


def _markdown_table_cells(row: str) -> list[str]:
    """Split a leading-pipe Markdown row without treating inline-code pipes as cells."""
    return [cell.text for cell in _table_cells(TextPart(row))]


def _table_cells(row: TextPart) -> list[TextPart]:
    charge(allocation=row.text.count('|') * 256 + len(row.text) * 4, work=len(row.text))
    row = row.stripped()
    text = row.text
    if text.startswith("|"):
        row = row.slice(1)
        text = row.text
    if text.endswith("|") and not _is_escaped(text, len(text) - 1):
        row = row.slice(0, -1)
        text = row.text

    cells: list[TextPart] = []
    start = 0
    code_run = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == "`" and not _is_escaped(text, index):
            end = index + 1
            while end < len(text) and text[end] == "`":
                end += 1
            run = end - index
            if code_run == 0:
                code_run = run
            elif run == code_run:
                code_run = 0
            index = end
            continue
        if char == "|" and code_run == 0 and not _is_escaped(text, index):
            cells.append(row.slice(start, index).stripped())
            start = index + 1
        index += 1
    cells.append(row.slice(start).stripped())
    return cells


def _escape_table_cell_fragment(value: str) -> str:
    out: list[str] = []
    for index, char in enumerate(value):
        if char == "|" and not _is_escaped(value, index):
            out.append("\\")
        out.append(char)
    return "".join(out)


def _split_table_cell_value(part: TextPart, max_rendered_chars: int) -> list[TextPart]:
    """Split a cell so Markdown escaping cannot push a fragment over budget."""
    if max_rendered_chars < 1:
        raise ValueError("table cell split budget must be positive")
    value = part.text
    if not value:
        return [part]
    parts: list[TextPart] = []
    start = 0
    index = 0
    rendered_chars = 0
    while index < len(value):
        atom_end = index + 1
        if value[index] == "\\" and atom_end < len(value):
            atom_end += 1
        atom = value[index:atom_end]
        atom_chars = len(_escape_table_cell_fragment(atom))
        if rendered_chars and rendered_chars + atom_chars > max_rendered_chars:
            parts.append(part.slice(start, index))
            start = index
            rendered_chars = 0
        rendered_chars += atom_chars
        index = atom_end
    parts.append(part.slice(start))
    return parts


def _render_table_cell_row(cell_count: int, cell_index: int, value: TextPart) -> TextPart:
    charge(allocation=cell_count * 32 + len(value.text) * 8 + 128, work=cell_count)
    cells = [""] * max(1, cell_count)
    cells[cell_index] = _escape_table_cell_fragment(value.text)
    text = "| " + " | ".join(cells) + " |"
    header = 0
    if value.header_length:
        header = (len(text) if value.header_length == len(value.text) else
                  2 + 3 * cell_index + len(_escape_table_cell_fragment(value.text[:value.header_length])))
    return TextPart(text, header)


def _split_giant_table_row(
    row: TextPart,
    row_number: int,
    payload_budget: int,
    header_cell_count: int,
) -> list[TextPart]:
    """Render every giant-row continuation as a complete labelled table row."""
    cells = _table_cells(row)
    cell_count = max(header_cell_count, len(cells), 1)
    units: list[TextPart] = []
    for cell_index, value in enumerate(cells):
        if not value.text:
            continue
        empty_row = _render_table_cell_row(cell_count, cell_index, TextPart(''))
        value_budget = payload_budget - len(empty_row.text) - _marker_reserve(
            payload_budget,
            ceiling=112,
        )
        if value_budget < 1:
            # Repeating a row with thousands of cells can consume the entire
            # envelope before any value is rendered. Preserve the original row
            # as bounded labelled text rather than aborting the document build.
            return _split_labeled_parts(
                row,
                payload_budget,
                f"table row {row_number}",
            )
        parts = _split_table_cell_value(value, value_budget)
        for part_index, part in enumerate(parts, start=1):
            marker = (
                f"<!-- table row {row_number} cell {cell_index + 1} "
                f"segment {part_index}/{len(parts)} -->"
            )
            rendered_row = _render_table_cell_row(
                cell_count,
                cell_index,
                part,
            )
            unit = rendered_row.framed(f"{marker}\n")
            if len(unit.text) > payload_budget:
                raise AssertionError("table row continuation exceeds payload budget")
            units.append(unit)
    if units:
        return units
    # An all-empty giant row is pathological but still gets bounded identity.
    return _split_labeled_parts(row, payload_budget, f"table row {row_number}")


def _split_table_block(block: TextPart, max_chars: int) -> list[TextPart]:
    """Split a giant table, repeating its header and separator per part."""
    lines = block.lines()
    if len(lines) < 2:
        return _split_labeled_parts(block, max_chars, "table")
    frame = TextPart.join(lines[:2], '\n')
    payload_budget = max_chars - len(frame.text) - _marker_reserve(max_chars)
    largest_row_label = f"table row {max(1, len(lines) - 2)}"
    if payload_budget < len(largest_row_label) + 16:
        # A frame that cannot fit cannot be repeated. Keep the output bounded
        # and locally identified instead of emitting an impossible envelope.
        return _split_labeled_parts(block, max_chars, "table")

    units: list[tuple[int, TextPart]] = []
    header_cell_count = len(_markdown_table_cells(lines[0].text))
    for row_number, row in enumerate(lines[2:], start=1):
        if len(row.text) <= payload_budget:
            units.append((row_number, row))
            continue
        units.extend(
            (row_number, part)
            for part in _split_giant_table_row(
                row,
                row_number,
                payload_budget,
                header_cell_count,
            )
        )
    if not units:
        return [frame]

    groups: list[list[tuple[int, TextPart]]] = []
    current: list[tuple[int, TextPart]] = []
    current_chars = 0
    for unit in units:
        separator = 1 if current else 0
        if current and current_chars + separator + len(unit[1].text) > payload_budget:
            groups.append(current)
            current = []
            current_chars = 0
            separator = 0
        current.append(unit)
        current_chars += separator + len(unit[1].text)
    if current:
        groups.append(current)

    parts: list[TextPart] = []
    total = len(groups)
    for index, group in enumerate(groups, start=1):
        marker = f"<!-- table segment {index}/{total} rows {group[0][0]}-{group[-1][0]} -->"
        payload = TextPart.join([part for _row, part in group], '\n').framed(f'{marker}\n')
        rendered = TextPart.join([frame, payload], '\n')
        if len(rendered.text) > max_chars:
            raise AssertionError("table continuation exceeds final envelope")
        parts.append(rendered)
    return parts


def _split_fence_block(
    block: TextPart,
    max_chars: int,
    span: AtomicSpan,
    opener: TextPart,
) -> list[TextPart]:
    """Split a giant fence and re-open/close its original marker per part."""
    lines = block.lines()
    closer = f"{span.container}{span.marker}"
    payload = lines[1:-1] if span.closed and len(lines) > 1 else lines[1:]
    payload_budget = (
        max_chars - len(opener.text) - len(closer) - _marker_reserve(max_chars)
    )
    if payload_budget < 1:
        return _split_labeled_parts(block, max_chars, "fence frame")

    units: list[tuple[int, TextPart]] = []
    for line_number, line in enumerate(payload, start=1):
        if span.container and not line.text.startswith(span.container):
            return _split_labeled_parts(block, max_chars, "fence frame")
        if len(line.text) <= payload_budget:
            units.append((line_number, line))
            continue
        container = span.container if line.text.startswith(span.container) else ""
        content = line.slice(len(container))
        content_budget = payload_budget - len(container)
        if content_budget < len(f"fence line {line_number}") + 16:
            return _split_labeled_parts(block, max_chars, "fence frame")
        units.extend(
            (line_number, part.framed(container))
            for part in _split_labeled_parts(
                content,
                content_budget,
                f"fence line {line_number}",
            )
        )
    if not units:
        rendered = opener.framed('<!-- fence segment 1/1 lines 0-0 -->\n', f'\n{closer}')
        if len(rendered.text) > max_chars:
            raise AssertionError("empty fence exceeds final envelope")
        return [rendered]

    groups: list[list[tuple[int, TextPart]]] = []
    current: list[tuple[int, TextPart]] = []
    current_chars = 0
    for unit in units:
        separator = 1 if current else 0
        if current and current_chars + separator + len(unit[1].text) > payload_budget:
            groups.append(current)
            current = []
            current_chars = 0
            separator = 0
        current.append(unit)
        current_chars += separator + len(unit[1].text)
    if current:
        groups.append(current)

    parts: list[TextPart] = []
    total = len(groups)
    for index, group in enumerate(groups, start=1):
        marker = f"<!-- fence segment {index}/{total} lines {group[0][0]}-{group[-1][0]} -->"
        rendered = TextPart.join([opener, *(part for _line, part in group)], '\n').framed(
            f'{marker}\n', f'\n{closer}',
        )
        if len(rendered.text) > max_chars:
            raise AssertionError("fence continuation exceeds final envelope")
        parts.append(rendered)
    return parts


def _oversized_lines(
    body: str,
    max_chars: int,
    spans: list[AtomicSpan],
) -> list[tuple[int, int, int, str]]:
    oversized = []
    pos = 0
    for line_number, line in enumerate(body.splitlines(keepends=True), start=1):
        line_end = pos + len(line)
        content = line.rstrip("\r\n")
        if len(content) > max_chars and atomic_at(pos, spans) is None:
            oversized.append((pos, line_end, line_number, content))
        pos = line_end
    return oversized


def split_long_body(
    body: str,
    *,
    max_chars: int = input_budget.MAX_SECTION_CHARS,
    _line_number_offset: int = 0,
) -> list[str]:
    """Split body into ≤MAX_SECTION_CHARS windows with overlap, never cutting
    inside a fenced code block or a markdown table.

    Prefers a sentence boundary near the cut so the split text stays readable;
    returns a single-element list when the body fits. Oversized tables and
    fences are structurally segmented with their frame and local identity
    repeated in every bounded continuation. An unterminated fence is bounded,
    synthetically closed, and then ordinary Markdown detection resumes.
    """
    return [part.text for part in split_body_parts(
        TextPart(body), max_chars=max_chars, _line_number_offset=_line_number_offset,
    )]


@bounded_parse
def split_body_parts(
    part: TextPart,
    *,
    max_chars: int = input_budget.MAX_SECTION_CHARS,
    _line_number_offset: int = 0,
) -> list[TextPart]:
    """Apply the same structural cuts while transporting a known header boundary."""
    body = part.text
    if max_chars < 64:
        raise ValueError("chunk body budget is too small")
    if len(body) <= max_chars:
        return [part]
    spans = atomic_spans(body)

    oversized_spans = [
        span for span in spans if span.end - span.start > max_chars or not span.closed
    ]
    if oversized_spans:
        parts: list[TextPart] = []
        cursor = 0
        line_number_offset = _line_number_offset
        for oversized in oversized_spans:
            prefix = part.slice(cursor, oversized.start)
            if prefix.text.strip():
                parts.extend(
                    split_body_parts(
                        prefix,
                        max_chars=max_chars,
                        _line_number_offset=line_number_offset,
                    )
                )
            atom = part.slice(oversized.start, oversized.end)
            if oversized.kind == "table":
                parts.extend(_split_table_block(atom, max_chars))
            else:
                opener = part.slice(oversized.start, oversized.start + len(oversized.opener))
                parts.extend(_split_fence_block(atom, max_chars, oversized, opener))
            line_number_offset += body[cursor : oversized.end].count("\n")
            cursor = oversized.end
        suffix = part.slice(cursor)
        if suffix.text.strip():
            parts.extend(
                split_body_parts(
                    suffix,
                    max_chars=max_chars,
                    _line_number_offset=line_number_offset,
                )
            )
        return [part for part in parts if part.text.strip()]

    oversized_lines = _oversized_lines(body, max_chars, spans)
    if oversized_lines:
        parts = []
        cursor = 0
        line_number_offset = _line_number_offset
        for start, end, line_number, line in oversized_lines:
            prefix = part.slice(cursor, start)
            if prefix.text.strip():
                parts.extend(
                    split_body_parts(
                        prefix,
                        max_chars=max_chars,
                        _line_number_offset=line_number_offset,
                    )
                )
            absolute_line_number = _line_number_offset + line_number
            parts.extend(
                _split_labeled_parts(
                    part.slice(start, start + len(line)),
                    max_chars,
                    f"line {absolute_line_number}",
                    words=True,
                )
            )
            line_number_offset += body[cursor:end].count("\n")
            cursor = end
        suffix = part.slice(cursor)
        if suffix.text.strip():
            parts.extend(
                split_body_parts(
                    suffix,
                    max_chars=max_chars,
                    _line_number_offset=line_number_offset,
                )
            )
        # Labeled hard segments do not overlap. Preserve their edge
        # characters exactly; trimming each part can delete whitespace from
        # the middle of the reconstructed source line.
        return [part for part in parts if part.text.strip()]

    parts: list[TextPart] = []
    pos = 0
    n = len(body)
    while pos < n:
        end = min(pos + max_chars, n)
        if end < n:
            in_atomic = atomic_at(end, spans)
            if in_atomic is not None:
                # Keep a bounded atomic block whole: cut before it when this
                # chunk already holds content, otherwise consume the block.
                end = in_atomic.start if in_atomic.start > pos else in_atomic.end
            else:
                # Look back for a sentence → paragraph → line boundary, but never
                # one that lands inside an atomic block; failing those, end
                # after the last space, so no piece ends inside a word.
                for needle in (". ", "\n\n", "\n"):
                    cut = body.rfind(needle, max(pos, end - 500), end)
                    if cut > pos and atomic_at(cut + len(needle), spans) is None:
                        end = cut + len(needle)
                        break
                else:
                    cut = word_end(body, pos, end, floor=part.header_length)
                    if atomic_at(cut, spans) is None:
                        end = cut
        parts.append(part.slice(pos, end).stripped())
        if end >= n:
            break
        # Advance. If the cut lands exactly at an atomic's start, begin the next chunk
        # there with no overlap — overlapping back would re-cut before the block
        # on every iteration. Otherwise apply the normal overlap, clearing it
        # out of any atomic it lands in.
        following = bisect.bisect_left(spans, end, key=_span_start)
        if following < len(spans) and spans[following].start == end:
            pos = end
        else:
            # Keep about the overlap's width of context, starting on a word.
            nxt = word_start(body, max(end - overlap_for_budget(max_chars), pos + 1), end)
            landed = atomic_at(nxt, spans)
            pos = landed.end if landed is not None and landed.end <= end else nxt
    return [p for p in parts if p.text]


__all__ = [
    "ContinuationLayout",
    "continuation_layout",
    "TextPart",
    "split_body_parts",
    "validate_header_length",
    "AtomicSpan",
    "SECTION_SPLIT_OVERLAP_CHARS",
    "atomic_at",
    "atomic_spans",
    "overlap_for_budget",
    "split_long_body",
    "split_plain_value",
    "word_end",
    "word_start",
]
