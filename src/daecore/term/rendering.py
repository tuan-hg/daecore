"""Static renderers: headers, steps, reports, summaries, panels, formatting.

The outline register: a bold title, rows indented two spaces, a verdict flush
left after a blank line, and hierarchy from weight and dimming alone. Colour
appears only on the marks ✓ ✗ ▲; commands and versions are bold, metadata is
dim, and ``fix:`` is italic. Success is quiet and anomalies carry a mark.
Everything here settles immediately; live rows belong to
:mod:`daecore.term.lifecycle` and :mod:`daecore.term.progress`, which this
module cooperates with through the live-region accessors.
"""
from __future__ import annotations

import errno
import math
import os
import re
import sys
import time
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from daecore.term.capabilities import (
    _resolve,
    glyph,
    live_width,
    style,
    term_width,
    use_color,
    use_unicode,
)
from daecore.term.live_region import (
    _active_lifecycle_flow,
    _resume_lifecycle_flow,
    _suspend_lifecycle_flow,
)
from daecore.term.safety import safe_text

_ANSI_RE = re.compile('\x1b\\[[0-9;]*m')  # strip SGR codes when measuring width

_STATUS = {
    'ok': ('✓', ('green',)),
    'fail': ('✗', ('red',)),
    'warn': ('▲', ('yellow',)),   # caution: applicable-but-degraded, distinct from skip
    'skip': ('‒', ('dim',)),      # not-applicable: muted, not a caution color
    'info': ('·', ('dim',)),
}

# Every static row starts two spaces in; a problem's reason, path and fix sit
# two more spaces in, under the problem's text.
_MARGIN = '  '


def status_mark(status: str, stream=None) -> str:
    """The uncolored mark ``step`` shows for ``status``, for log notes written without it."""
    return glyph(_STATUS[status][0], stream)


_COMMAND_T0: ContextVar[float | None] = ContextVar('daecore_command_t0', default=None)


@contextmanager
def command_timing(started: float | None = None):
    """Scope flat-command elapsed metadata to one CLI dispatch, from ``started`` when it
    began earlier, such as in the install code that handed it over."""
    token = _COMMAND_T0.set(time.monotonic() if started is None else started)
    try:
        yield
    finally:
        _COMMAND_T0.reset(token)


def _row_width(stream) -> int:
    """Share the live region's terminal margin with completed rows."""
    return live_width(stream)


def _timed(text: str, elapsed: str, stream) -> str:
    """Put dim timing beside the operation, before its optional detail."""
    if not elapsed:
        return text
    if not text:
        return style(elapsed, 'dim', stream=stream)
    return text + style(f' {glyph("·", stream)} {elapsed}', 'dim', stream=stream)


def _wrap_row(text: str, width: int, *, prefix: str = '', hang: str = '') -> str:
    """Wrap one complete styled row.

    The first line keeps the row's own leading margin and all of the width
    after ``prefix``; every later line starts under ``hang``. A row that fits
    the width is never wrapped.
    """
    first, *lines = text.split('\n')
    body = first.lstrip(' ')
    lead = prefix + first[:len(first) - len(body)]
    head = wrap_text(body, max(1, width - _visible_len(lead)))[0]
    # The words after the first line continue under the hang.
    rest = body[len(head):].lstrip(' ')
    room = max(1, width - _visible_len(hang))
    tail = [hang + chunk for line in ([rest] if rest else []) + lines for chunk in wrap_text(line, room)]
    return '\n'.join([lead + head, *tail])


def _cell_width(char: str) -> int:
    if unicodedata.category(char) in {'Mn', 'Me', 'Cf'}:
        return 0
    return 2 if unicodedata.east_asian_width(char) in {'W', 'F'} else 1


def _visible_len(text: str) -> int:
    """Terminal cells, excluding SGR and combining/format characters."""
    plain = _ANSI_RE.sub('', text)
    return len(plain) if plain.isascii() else sum(map(_cell_width, plain))


def _flush_terminal(stream) -> None:
    """Flush display output without replacing the command's real result.

    Windows can invalidate an inherited console handle while a long-running
    update is completing.  The text may already have been accepted by the
    stream when its final flush raises ``EINVAL``.  A dead terminal cannot be
    repaired by the command, but it also must not turn completed product work
    into a false command failure.  Real storage errors such as a full output
    file still propagate here; ``_emit_text`` drops them only for stderr.
    """
    try:
        stream.flush()
    except OSError as exc:
        vanished_windows_console = (
            os.name == "nt"
            and exc.errno == errno.EINVAL
            and (stream is sys.stdout or stream is sys.stderr)
        )
        if not vanished_windows_console:
            raise


def _align_right(left: str, right_part: str, stream, *, width: int) -> str:
    """Keep complete text and metadata inside a terminal; preserve piped rows.

    A row too long for the terminal wraps under its own text: continuation
    rows keep ``left``'s indent, so a wrapped title never falls to column 0.
    """
    gap = width - _visible_len(left) - _visible_len(right_part)
    try:
        is_tty = bool(stream.isatty())
    except Exception:  # noqa: BLE001 - unknown streams retain full captured rows
        is_tty = False
    if gap >= 2 or not is_tty:
        return f'{left}{" " * max(2, gap)}{right_part}'
    body = left.lstrip(' ')
    lead = left[:len(left) - len(body)]
    chunks = wrap_text(body, max(8, width - _visible_len(lead)))
    rows = [lead + chunks[0], *(lead + chunk for chunk in chunks[1:])]
    gap = width - _visible_len(rows[-1]) - _visible_len(right_part)
    if gap >= 2:
        rows[-1] += ' ' * gap + right_part
    else:
        rows.extend(' ' * max(0, width - _visible_len(row)) + row
                    for row in wrap_text(right_part, width))
    return '\n'.join(rows)


_BACKTICKED = re.compile(r'`([^`\n]+)`')
# A backticked command never breaks across lines: its spaces hide behind this
# private-use character while text wraps.
_HELD_SPACE = ''


def command(text: str, *, stream=None) -> str:
    """A command, as a person types it: bold on a colour terminal, plain otherwise."""
    return style(safe_text(text), 'bold', stream=_resolve(stream))


def for_details(command_text: str) -> str:
    """The one pointer to more detail, as interface copy: ``daecore status -v for details``.

    The command is backticked, so copy renderers show it bold and never break it.
    """
    return f'`{command_text}` for details'


def version(value: str) -> str:
    """A version as every screen shows it: ``v0.3.1``."""
    text = safe_text(value).strip()
    return text if text.startswith('v') else f'v{text}'


def _marked(text: str, codes: tuple[str, ...], stream) -> str:
    """Interface copy in ``codes``, with each backticked command shown bold on
    a colour terminal, without its backticks. Without colour the backticks
    stay: they are the command's only mark in plain text."""
    if '`' not in text or not use_color(stream):
        return style(text, *codes, stream=stream) if codes else text
    parts = _BACKTICKED.split(text)
    return ''.join(
        command(part, stream=stream) if index % 2
        else (style(part, *codes, stream=stream) if codes else part)
        for index, part in enumerate(parts) if part
    )


def _wrap_copy(text: str, width: int, *, keep_together: tuple[str, ...] = ()) -> list[str]:
    """Wrap interface copy to ``width`` cells. A backticked command is never
    split: one wider than the row keeps a line of its own, whole, so it still
    copies as one command when the terminal soft-wraps it."""
    if width <= 0:
        return [text]
    held = _BACKTICKED.sub(lambda match: match[0].replace(' ', _HELD_SPACE), text)
    for phrase in keep_together:
        held = held.replace(phrase, phrase.replace(' ', _HELD_SPACE))
    rows: list[str] = []
    run: list[str] = []
    for word in held.split(' '):
        if _BACKTICKED.search(word) and _visible_len(word) > width:
            if run:
                rows.extend(wrap_text(' '.join(run), width))
                run = []
            rows.append(word)
        else:
            run.append(word)
    if run or not rows:
        rows.extend(wrap_text(' '.join(run), width))
    return [row.replace(_HELD_SPACE, ' ') for row in rows]


# Lower-case names that keep their small first letter at the start of a sentence.
_SMALL_NAMES = frozenset({'daecore', 'git', 'iOS', 'macOS', 'pipx', 'uv'})


def _sentence(text: str) -> str:
    """A verdict's note on its own line reads as a sentence: it starts with a
    capital letter. Only outcome notes take this rule; a row's detail can be
    data, such as a memory's text, and is always shown as written."""
    first = text.split(' ', 1)[0].rstrip('.,;:!?')
    if first.isalpha() and first[0].islower() and first not in _SMALL_NAMES:
        return text[0].upper() + text[1:]
    return text


def _with_reason(text: str, reason: str | None, stream) -> str:
    """``text`` continued on its row by ``reason``, dim after a dash and shown as written."""
    if not reason:
        return text
    dash = style(f'{glyph("—", stream)} ', 'dim', stream=stream)
    return f'{text} {dash}{_marked(reason, ("dim",), stream)}'


def _lone_command(action: str) -> bool:
    """Whether an action is exactly one ``daecore`` command, with no sentence around it."""
    return action.startswith('daecore ') and not re.search(r'[,;`]|\. |\.$', action)


def _fix_text(action: str, stream) -> str:
    """An action's text: a lone ``daecore`` command reads as a command, and
    backticked commands inside a sentence do too."""
    action = safe_text(action)
    return command(action, stream=stream) if _lone_command(action) else _marked(action, (), stream)


def fix_lines(action: str, *, indent: str, width: int = 0, stream=None) -> list[str]:
    """``fix: <action>`` under a problem, the way every problem closes.

    With ``width`` the action wraps, never inside a backticked command, and
    continues under its own first word; without it, it stays one line."""
    s = _resolve(stream)
    action = safe_text(action)
    lone = _lone_command(action)
    room = width - _visible_len(indent) - 5 if width else 0
    rows = _wrap_copy(action, room) if room >= 8 else [action]

    def styled(row: str) -> str:
        return command(row, stream=s) if lone else _marked(row, (), s)

    return [indent + style('fix:', 'italic', stream=s) + ' ' + styled(rows[0]),
            *(indent + ' ' * 5 + styled(row) for row in rows[1:])]


def _emit_text(stream, text: str, *, pause_flow: bool = True) -> None:
    """Write ordinary terminal output above whichever renderer owns the row.

    Stderr carries only diagnostics, so a closed, broken or full stderr loses
    the text rather than failing the work that reported it. Other streams carry
    results, and their errors propagate. ``pause_flow=False`` leaves the
    stream's flow alone, for a timer's line: a flow without a live renderer
    has no row to pause, and only the flow's own thread may change it.
    """
    from daecore.term.live_region import _active_live_renderer

    try:
        renderer = _active_live_renderer(stream)
        if renderer is not None:
            from rich.text import Text

            renderer.console.print(Text.from_ansi(text), end='', soft_wrap=True)
            return
        token = _suspend_lifecycle_flow(stream) if pause_flow else (None, False)
        try:
            stream.write(text)
            _flush_terminal(stream)
        finally:
            _resume_lifecycle_flow(token)
    except (OSError, ValueError):
        if stream is not sys.stderr:
            raise


def emit_line(text: str, *, stream=None, required: bool = False) -> None:
    """Write one plain diagnostic line without corrupting a live flow row.

    The raw-print escape hatch for modules below the term renderers: a bare
    ``print`` to a stream hosting an animating flow lands ON the spinner row,
    and every repaint then drags a stale copy of the row behind it. This
    suspends the flow, writes exactly one newline-terminated line, and
    resumes. Behaves like a plain print when no flow is live.
    """
    out = _resolve(stream)
    line = safe_text(text).rstrip('\n') + '\n'
    if required:
        # A one-time result must reach the terminal even if diagnostics use stderr.
        token = _suspend_lifecycle_flow(out)
        try:
            out.write(line)
            out.flush()
        finally:
            _resume_lifecycle_flow(token)
    else:
        _emit_text(out, line)


def header(title: str, subtitle: str | None = None, *, stream=None) -> None:
    """A blank line then a bold ``title`` with ``subtitle`` right-aligned dim.

    Hierarchy comes from weight and dimming alone, with no mark or border. The
    logo belongs to ``brand_panel`` (rare moments); everyday verbs stay
    typographic.
    """
    s = _resolve(stream)
    left = style(safe_text(title), 'bold', stream=s)
    if subtitle:
        # A subtitle stays near its title on wide terminals and in captured logs.
        line = _align_right(left, style(safe_text(subtitle), 'dim', stream=s), s,
                            width=min(term_width(s), 80) - 1)
    else:
        line = left
    _emit_text(s, '\n' + line + '\n')


def section(title: str, *, stream=None) -> None:
    """A group heading inside a verb's output: a blank line, then the bold
    title at the margin, exactly like a :func:`panel` title.

    Rows beneath it are indented, so the unindented bold title separates the
    group without a mark or rule that could be read as one more row.
    """
    s = _resolve(stream)
    _emit_text(s, '\n' + style(safe_text(title), 'bold', stream=s) + '\n')


def block(text: str, *, stream=None, styled: bool = False) -> None:
    """Emit a complete human-rendered block without adding terminal chrome.

    Use this for specialist renderers that already own their internal headings,
    blank lines, indentation, and status marks. The terminal boundary preserves
    that hierarchy and supplies a final newline. ``styled`` is reserved for
    text assembled from trusted renderer output; ordinary data is escaped.
    """
    s = _resolve(stream)
    rendered = str(text) if styled else safe_text(text)
    _emit_text(s, rendered if rendered.endswith('\n') else rendered + '\n')


def paragraph(text: str, *, indent: int = 0, preserve_whitespace: bool = False, stream=None, styled: bool = False,
              copy: bool = False) -> None:
    """Wrap complete prose or quoted evidence; preserve lines through a pipe.

    ``copy`` marks Daecore's own text, whose backticked commands show bold and
    never break; quoted evidence never sets it, so its backticks stay as written.
    """
    s = _resolve(stream)
    margin = ' ' * indent
    width = max(1, term_width(s) - indent) if s.isatty() else 0
    if copy:
        rows = [row for line in safe_text(text).split('\n') for row in _wrap_copy(line, width)]
        _emit_text(s, '\n'.join(margin + _marked(row, (), s) for row in rows) + '\n')
        return
    lines = []
    for line in (str(text) if styled else safe_text(text)).split('\n'):
        # Source indentation is evidence too. Keep it on continuation rows,
        # and retain interior spaces even when they fall at a wrap boundary.
        leading = line[:len(line) - len(line.lstrip(' '))] if width and preserve_whitespace else ''
        if width and len(leading) >= width:
            # No room remains for text. Soft-wrap the original line instead
            # of expanding it into one fully indented row per character.
            lines.append(margin + line)
            continue
        body = line[len(leading):]
        available = max(1, width - len(leading)) if width else 0
        lines.extend(margin + leading + row for row in wrap_text(body, available, preserve_whitespace=preserve_whitespace))
    _emit_text(s, '\n'.join(lines) + '\n')


# A line that starts a list item, heading, quote or table row keeps its own row.
_BLOCK_START = re.compile(r'(?:[-*+] |#{1,6} |> |\||\d+[.)] )')
# A bullet with the spaces after it; the item's later rows start under its text.
_BULLET = re.compile(r'[-*+] +')
# A line that opens with a short label, like ``Reason:`` or ``**Why:**``, is a
# field: it starts a new row, and its own soft-wrapped lines still join it.
_FIELD = re.compile(r"(?:\*\*)?[A-Za-z][\w ./()'-]{0,30}:(?:\*\*)?(?: |$)")


def _reflow(text: str) -> list[tuple[str, bool]]:
    """Join soft-wrapped prose; keep blank lines, fields, structure and code
    as stored.

    Each row says whether it is verbatim (code or indented text), whose
    spacing is evidence too.
    """
    rows: list[tuple[str, bool]] = []
    fenced = prose = False
    for raw in text.split('\n'):
        line = raw.rstrip()
        stripped = line.lstrip()
        if stripped.startswith('```'):
            fenced, prose = not fenced, False
            rows.append((line, True))
        elif fenced or not stripped or stripped != line or _BLOCK_START.match(stripped):
            rows.append((line, fenced or stripped != line))
            prose = False
        elif prose and not _FIELD.match(stripped):
            rows[-1] = (rows[-1][0] + ' ' + stripped, False)
        else:
            rows.append((line, False))
            prose = True
    return rows


def excerpt(text: str, *, max_lines: int, inspect: str, complete: bool = True, indent: int = 4,
            stream=None) -> None:
    """Quoted evidence as a card body: prose reflowed to the terminal, lists,
    headings and code on their own lines, at most ``max_lines`` rows, then a
    pointer to the full record. The words are never changed."""
    s = _resolve(stream)
    try:
        tty = bool(s.isatty())
    except Exception:  # noqa: BLE001 - a stream without isatty is captured
        tty = False
    width = max(1, term_width(s) - indent) if tty else 0
    shown: list[str] = []
    for row, verbatim in _reflow(safe_text(text)):
        lead = len(row) - len(row.lstrip(' '))
        bullet = _BULLET.match(row, lead)
        hang = bullet.end() if bullet else lead
        if not width or not row or hang >= width:
            # A pipe gets each row whole, as on a wide terminal; so does a
            # row with no room left.
            shown.append(row)
            continue
        first, *rest = wrap_text(row[hang:], width - hang, preserve_whitespace=verbatim)
        shown.extend([row[:hang] + first, *(' ' * hang + piece for piece in rest)])
    hidden = shown[max_lines:]
    shown = shown[:max_lines]
    while shown and not shown[-1].strip():
        shown.pop()
    margin = ' ' * indent
    lines = [margin + row if row else '' for row in shown]
    remaining = sum(1 for row in hidden if row.strip())
    if remaining or not complete:
        more = count(remaining, 'more line') if remaining else 'more text'
        lines.append(margin + _marked(f'{glyph("…", s)} {more} {glyph("·", s)} {for_details(safe_text(inspect))}', ('dim',), s))
    if lines:
        _emit_text(s, '\n'.join(lines) + '\n')


def step(
    status: str,
    label: str,
    *,
    detail: str | None = None,
    elapsed: str | None = None,
    persistent: bool = False,
    path: str | None = None,
    fix: str | None = None,
    keep_together: tuple[str, ...] = (),
    stream=None,
) -> None:
    """One step row: success is quiet, anomalies carry a mark.

    ``status`` is ok | fail | warn | skip | info. An ``ok`` row is plain text
    with no mark; the verdict carries the one success mark. ``detail`` sits
    after the label as a dim ``— reason``, continuing the row, when it fits;
    otherwise it moves beneath the text. It is shown as written, because it
    can be data, such as a memory's text. ``path`` follows on
    its own unbroken line so it copies cleanly, and ``fix`` closes the
    problem with one ``fix:`` line. Inside a lifecycle flow, routine
    ``ok``/``info`` events borrow the live row instead. Set
    ``persistent=True`` only for durable receipts, granted approvals, undo
    commands, and required recovery/next-action guidance.
    """
    s = _resolve(stream)
    label = safe_text(label)
    detail = safe_text(detail) if detail is not None else None
    elapsed = safe_text(elapsed) if elapsed is not None else None
    flow = _active_lifecycle_flow(s)
    if flow is not None and status in {'ok', 'info'} and not persistent and path is None and fix is None:
        flow._show_transient(label, detail)
        return
    if status == 'ok':
        head = _MARGIN + _marked(label, (), s)
        indent = _MARGIN
    else:
        mark_ch, codes = _STATUS.get(status, ('·', ()))
        head = f'{_MARGIN}{style(glyph(mark_ch, s), *codes, stream=s)} {_marked(label, (), s)}'
        indent = _MARGIN + '  '
    width = _row_width(s)
    tty = _is_tty(s)
    head = _timed(head, elapsed or '', s)
    beneath: list[str] = []
    if detail:
        inline = _with_reason(head, detail, s)
        # Captured rows stay complete lines, as on a wide terminal; only a
        # terminal moves a long reason beneath its label.
        if not tty or _visible_len(inline) <= width:
            head = inline
        else:
            room = max(8, width - _visible_len(indent))
            beneath.extend(indent + _marked(chunk, (), s) for chunk in _wrap_copy(detail, room, keep_together=keep_together))
    rows = [_wrap_row(head, width, hang=indent) if tty else head]
    rows.extend(beneath)
    if path:
        rows.append(indent + style(safe_text(path), 'dim', stream=s))
    if fix:
        # One line, as typed: a command written without backticks must never break.
        rows.extend(fix_lines(fix, indent=indent, stream=s))
    _emit_text(s, '\n'.join(row.rstrip() for row in rows) + '\n')


def _is_tty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:  # noqa: BLE001 - unknown streams keep complete captured rows
        return False


def fix_hint(action: str, *, stream=None) -> None:
    """The next-action line, ``fix: <action>``, under the problem it closes.

    The one convention every ``✗``/``▲`` with a remedy follows: the error
    itself names the exact command, so dependency ordering and repair are
    taught by the output rather than by documentation.
    """
    s = _resolve(stream)
    _emit_text(s, '\n'.join(fix_lines(action, indent=_MARGIN + '  ', stream=s)) + '\n')


def next_steps(items, *, title: str = 'Next', stream=None) -> None:
    """The closing Next block, shown only when a command leaves a real next step.

    Each item is plain text or ``(text, command)``; a command follows its
    text as typed, bold on a colour terminal.
    """
    s = _resolve(stream)
    rows = ['', _MARGIN + style(safe_text(title), 'bold', stream=s)]
    for item in items:
        text, typed = item if isinstance(item, tuple) else (item, None)
        row = _MARGIN + '  ' + _marked(safe_text(text), (), s)
        if typed:
            row += (' ' if text else '') + command(typed, stream=s)
        rows.append(row)
    _emit_text(s, '\n'.join(rows) + '\n')


def state_notice(
    title: str,
    *,
    detail: str,
    action_label: str,
    action: str,
    stream=None,
) -> None:
    """Render an intentional non-running state without failure semantics.

    Used for lifecycle posture such as a deliberately disabled installation:
    the command did not fail after starting, so a red ``fail`` row is false.
    The shared neutral mark names the state, followed by one plain
    explanation and one exact recovery action.
    """
    s = _resolve(stream)
    mark = style(glyph('·', s), 'dim', stream=s)
    _emit_text(
        s,
        f'{_MARGIN}{mark} {style(safe_text(title), "bold", stream=s)}\n'
        f'{_MARGIN}  {_marked(safe_text(detail), ("dim",), s)}\n'
        f'{_MARGIN}  {style(safe_text(action_label) + ":", "italic", stream=s)} '
        f'{_fix_text(action, s)}\n',
    )


def wrap_text(text: str, width: int, *, preserve_whitespace: bool = False) -> list[str]:
    """Greedy word-wrap ``text`` to ``width`` visible columns.

    Breaks on spaces; a single token longer than ``width`` (a long path/URL) is
    hard-split so it still fits the column. Always returns at least one line.
    """
    if width <= 0 or _visible_len(text) <= width:
        return [text]
    lines: list[str] = []
    cur = ''
    cur_width = 0
    separator = '' if preserve_whitespace else ' '
    words = re.findall(r' +|[^ ]+', text) if preserve_whitespace else text.split(' ')
    for word in words:
        word_width = _visible_len(word)
        if word_width > width:
            if cur:
                lines.append(cur)
            chunk: list[str] = []
            cells = 0
            # SGR sequences occupy no cells and must never be split. The
            # style stays active across inserted line breaks until its reset.
            for char in re.findall(r'\x1b\[[0-9;]*m|.', word, flags=re.DOTALL):
                size = 0 if _ANSI_RE.fullmatch(char) else _cell_width(char)
                if chunk and size and cells + size > width:
                    lines.append(''.join(chunk))
                    chunk = []
                    cells = 0
                chunk.append(char)
                cells += size
            cur, cur_width = ''.join(chunk), cells
            continue
        if not cur:
            cur = word
            cur_width = word_width
        elif cur_width + len(separator) + word_width <= width:
            cur = cur + separator + word
            cur_width += len(separator) + word_width
        else:
            lines.append(cur)
            cur = word
            cur_width = word_width
    lines.append(cur)
    return lines


def report(rows, *, stream=None, indent: int = 2) -> None:
    """Aligned status rows — ``  ✓ label   detail`` — the checklist shape.

    Unlike step lines, every row keeps its status glyph: in a checklist the
    per-row state IS the data. Labels pad to one column; details render dim
    beside them. A detail too long for the line wraps with a hanging indent
    on an interactive terminal; a captured/redirected stream gets one
    un-wrapped line per row, so piped and CI output stays stable and
    grep-able. On a terminal too narrow for the aligned column the detail
    stacks beneath its label instead.

    ``rows`` is a sequence of ``(status, label, detail)``; ``status`` keys
    into the shared glyph/color map (ok | fail | warn | skip | info).
    ``indent`` widens the left margin (default 2) — rows rendered beneath a
    :func:`section` header pass 4 so the hierarchy reads in the indentation.
    """
    s = _resolve(stream)
    norm = [
        (st, safe_text(label), '' if detail is None else safe_text(detail))
        for st, label, detail in rows
    ]
    if not norm:
        return
    margin = ' ' * max(0, int(indent))
    margin_w = _visible_len(margin)
    label_w = max(_visible_len(label) for _, label, _ in norm)
    is_tty = _is_tty(s)
    # Geometry: margin + mark + ' ' + padded label + '  ' before the detail.
    value_col = label_w + margin_w + 4
    cont_indent = ' ' * value_col
    tw = term_width(s)
    # Below this much room for the detail, the aligned two-column layout would
    # crush it into a few-char ribbon (long labels eat the width on a narrow
    # terminal). Fall back to a stacked layout so it stays readable at ANY width.
    _MIN_VALUE_W = 24
    stacked = is_tty and (tw - value_col) < _MIN_VALUE_W
    out: list[str] = []
    for st, label, detail in norm:
        mark_ch, codes = _STATUS.get(st, ('·', ()))
        mark = style(glyph(mark_ch, s), *codes, stream=s)
        if not detail or stacked:
            # Durable labels stay complete; only temporary live text may clip.
            labels = wrap_text(label, max(1, tw - margin_w - 2)) if is_tty else [label]
            out.append(f'{margin}{mark} {labels[0]}')
            out.extend(margin + '  ' + chunk for chunk in labels[1:])
            if not detail:
                continue
            stack_indent = margin + '    '
            vw = max(1, tw - _visible_len(stack_indent))
            out.extend(stack_indent + _marked(c, ('dim',), s) for c in wrap_text(detail, vw))
            continue
        padding = ' ' * (label_w - _visible_len(label))
        head = f'{margin}{mark} {label}{padding}  '
        value_w = max(16, tw - value_col) if is_tty else 0
        chunks = wrap_text(detail, value_w) if value_w else [detail]
        out.append(head + _marked(chunks[0], ('dim',), s))
        out.extend(cont_indent + _marked(c, ('dim',), s) for c in chunks[1:])
    _emit_text(s, '\n'.join(out) + '\n')


def summary(
    text: str,
    *,
    elapsed: str | None = None,
    ok: bool | None = True,
    notes: tuple[str, ...] = (),
    stream=None,
) -> None:
    """Render one terminal verdict with elapsed time beside the outcome, and
    each of ``notes`` as a dim line beneath it, as a titled flow's detail reads.

    ``True`` is success, ``False`` is failure, and ``None`` is attention. The
    tri-state keeps a warning-only command from ending with a contradictory
    failure mark.
    """
    s = _resolve(stream)
    if elapsed is None:
        started = _COMMAND_T0.get()
        elapsed = fmt_secs(max(0.0, time.monotonic() - started)) if started else '0.0s'
    line = _timed(verdict_line('partial' if ok is None else 'complete' if ok else 'failed', text, s),
                  safe_text(elapsed), s)
    room = 0
    if _is_tty(s):
        line = _wrap_row(line, _row_width(s), hang='  ')
        room = max(8, _row_width(s) - 2)
    rows = ['', line, *('  ' + _marked(chunk, ('dim',), s) for note in notes
                        for chunk in _wrap_copy(safe_text(note), room))]
    _emit_text(s, '\n'.join(rows) + '\n')


# A verdict's mark carries its colour; its words are bold.
_VERDICT_MARKS = {
    'complete': ('✓', ('green',)),
    'partial': ('▲', ('yellow',)),
    'interrupted': ('‒', ('yellow',)),
    'failed': ('✗', ('red',)),
    'skip': ('‒', ('dim',)),
}


def verdict_line(outcome: str | None, text: str, stream) -> str:
    """A command's closing verdict, flush left: the coloured mark, then bold words.

    ``outcome`` is complete | partial | interrupted | failed | skip, or None
    for a verdict that only reports, which carries no mark."""
    words = _marked(safe_text(text), ('bold',), stream)
    if outcome is None:
        return words
    mark_ch, codes = _VERDICT_MARKS[outcome]
    return style(glyph(mark_ch, stream), *codes, stream=stream) + ' ' + words


def panel(
    title: str,
    rows,
    *,
    title_styles=('bold',),
    subtitle: str | None = None,
    stream=None,
) -> None:
    """A flat titled block: a bold title, then aligned ``label  value`` rows.

    The box border is retired (flat-minimal register) — hierarchy comes from
    weight and dimming. A ``subtitle`` renders dim beneath the title. Each row
    is ``(label, value)``, ``(label, value, value_styles)`` or ``(label, value,
    value_styles, label_styles)``; the third element colors just that value
    (e.g. green ``ready`` / red ``down``) and the fourth replaces the dim label,
    as for a bold total. A value that is a sequence of lines puts each line
    beneath the first, in the value column, as a list of folders reads. Labels
    right-align to one column. Narrow terminals wrap or stack complete fields;
    pipes keep full rows.
    """
    s = _resolve(stream)
    norm = [
        (safe_text(r[0]),
         tuple(safe_text(line) for line in (r[1] if isinstance(r[1], (list, tuple)) else (r[1],))) or ('',),
         tuple(r[2]) if len(r) >= 3 and r[2] else (), tuple(r[3]) if len(r) >= 4 and r[3] else ('dim',))
        for r in rows
    ]
    label_w = max((_visible_len(k) for k, *_ in norm), default=0)
    tw = term_width(s)
    is_tty = _is_tty(s)

    def heading(text):
        return (wrap_text(safe_text(text), tw - 1) if is_tty else [safe_text(text)]) if text else []

    out = ['', *(style(t, *title_styles, stream=s) for t in heading(title)),
           *(style(t, 'dim', stream=s) for t in heading(subtitle))]
    for k, lines, vstyles, kstyles in norm:
        prefix = '  ' + ' ' * (label_w - _visible_len(k)) + k + '  '
        prefix_width = _visible_len(prefix)
        if is_tty and tw - prefix_width < 24:
            out.extend('  ' + style(chunk, *kstyles, stream=s)
                       for chunk in wrap_text(k, tw - 2))
            out.extend('    ' + _marked(chunk, vstyles, s)
                       for line in lines for chunk in wrap_text(line, tw - 4))
        else:
            values = [chunk for line in lines for chunk in (wrap_text(line, tw - prefix_width) if is_tty else [line])]
            out.append(style(prefix, *kstyles, stream=s) + _marked(values[0], vstyles, s))
            out.extend(' ' * prefix_width + _marked(chunk, vstyles, s) for chunk in values[1:])
    _emit_text(s, '\n'.join(out) + '\n')


def review(rows, attention=(), *, stream=None) -> None:
    """A plan under review, before the question that approves it: aligned ``(label, value)`` rows without a
    heading, then each paragraph that needs attention, set apart by a blank line. Its first line names it; the
    question's own blank line follows, from the approval that asks it."""
    s = _resolve(stream)
    panel('', rows, stream=s)
    for text in attention:
        emit_line('', stream=s)
        for line in text.split('\n'):
            paragraph(line, indent=2, copy=True, stream=s)


# Bar cells, shared by progress rows and distributions: binary ▮/▯ cells, no
# partials, no caps. Fill is bold (colour belongs to outcome marks); the
# remainder is dim.
_BAR_FILLED = '▮'
_BAR_EMPTY = '▯'
_DISTRIBUTION_CELLS = 12


def _bar(done: int, total: int, width: int, *, stream=None) -> str:
    """A proportional bar of visible width ``width``.

    Capable UTF-8 terminals get statusline-style cells — bold ``▮`` fill,
    dim ``▯`` remainder. Legacy encodings use ``[####....]``;
    pipes and NO_COLOR omit color while retaining supported glyphs, so the width
    is stable and nothing leaks escape codes."""
    frac = max(0.0, min(1.0, (done / total) if total > 0 else 0.0))
    if use_unicode(stream):
        whole = min(width, int(round(frac * width)))
        filled = style(_BAR_FILLED * whole, 'bold', stream=stream)
        rest = style(_BAR_EMPTY * (width - whole), 'dim', stream=stream)
        return f'{filled}{rest}'
    filled = int(frac * width)
    return f"[{'#' * filled}{'.' * (width - filled)}]"


def share(part: int, whole: int) -> str:
    """A part of a whole as a percentage. A part under one percent reads
    ``<1%``, so a few among many never read as none."""
    percent = 100 * part / whole if whole > 0 else 0.0
    return '<1%' if 0 < percent < 1 else f'{round(percent)}%'


def distribution(title: str, rows, *, total: int, subtitle: str | None = None, stream=None) -> None:
    """A titled share of a whole: each part's bar cells, percentage and count.

    ``rows`` holds ``(label, count)`` pairs in display order and ``total`` is
    the whole they share. Labels align like a :func:`panel`'s; the bar is the
    progress row's own cells, so colour reaches only a capable terminal and a
    pipe keeps the same glyphs without escape codes.
    """
    s = _resolve(stream)
    norm = [(safe_text(label), int(count)) for label, count in rows]
    if not norm:
        return
    label_w = max(_visible_len(label) for label, _ in norm)
    count_w = max(len(f'{count:,}') for _, count in norm)
    out = ['', style(safe_text(title), 'bold', stream=s)]
    if subtitle:
        out.append(style(safe_text(subtitle), 'dim', stream=s))
    for label, count in norm:
        prefix = '  ' + ' ' * (label_w - _visible_len(label)) + label + '  '
        out.append(style(prefix, 'dim', stream=s) + _bar(count, total, _DISTRIBUTION_CELLS, stream=s)
                   + f'  {share(count, total):>4}  {count:>{count_w},}')
    _emit_text(s, '\n'.join(out) + '\n')


def fmt_secs(seconds: float) -> str:
    if seconds >= 60:
        m, s = divmod(int(round(seconds)), 60)
        return f'{m}m {s:02d}s'
    return f'{seconds:.1f}s'


def _fmt_eta_coarse(seconds: float) -> str:
    if seconds < 5:
        return ''
    if seconds < 60:
        return f'~{int(round(seconds / 5) * 5)}s'
    if seconds < 3600:
        return f'~{max(1, int(round(seconds / 60)))} min'
    total_minutes = int(round(seconds / 60))
    hours, minutes = divmod(total_minutes, 60)
    return f'~{hours}h {minutes}m'


def format_when(value) -> str:
    """When something happened, as every human screen shows it: a moment in local time,
    ``13 Oct 19:38``, or a day, ``13 Oct``, with the year when it differs from this year's.

    Accepts epoch seconds, a timezone-aware ``datetime``, a ``date``, or ISO text for either; a
    day stays a day rather than becoming a fabricated midnight. The machine's calendar gives both the
    moment's local time and the current year; zone names are omitted because the reader's own clock is
    the reference. Exact timestamps belong to ``--json``.
    """
    from datetime import date, datetime

    from daecore.time_utils import calendar, epoch_instant, parse_time, utc_now

    local = calendar()
    this_year = local.wall(utc_now()).year
    if isinstance(value, str) and len(value) == 10:
        value = date.fromisoformat(value)
    if isinstance(value, date) and not isinstance(value, datetime):
        return f'{value.day} {value:%b}' + ('' if value.year == this_year else f' {value.year}')
    instant = (value if isinstance(value, datetime) else parse_time(value) if isinstance(value, str)
               else epoch_instant(value))
    if instant is None:
        raise ValueError(f'not a moment: {value!r}')
    moment = local.wall(instant)
    if moment.year != this_year:
        return f'{moment.day} {moment:%b %Y %H:%M}'
    return f'{moment.day} {moment:%b %H:%M}'


def format_ago(seconds: float) -> str:
    """An age: ``just now``, ``2 min ago``, ``3 h ago``, ``2 days ago``."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return 'just now'
    if seconds < 3600:
        return f'{int(seconds // 60)} min ago'
    if seconds < 172800:
        return f'{int(seconds // 3600)} h ago'
    days = int(seconds // 86400)
    return f'{days} days ago'


def count(value: int, noun: str, plural: str | None = None) -> str:
    """A counted noun with thousands separators: ``1 chunk``, ``4,753 chunks``."""
    return f'{value:,} {noun if value == 1 else plural or noun + "s"}'


_BYTE_SCALES = {'B': 1, 'KiB': 1 << 10, 'MiB': 1 << 20, 'GiB': 1 << 30}


def measured(done: int, total: int, *, unit: str | None = None) -> str:
    """Measured work beside a bar: ``14/32``, or ``380/500 MiB`` when ``unit`` is
    ``'bytes'``. Both numbers use the total's unit, so the unit is written once."""
    if unit != 'bytes':
        return f'{done:,}/{total:,}'
    number, name = format_bytes(total).split(' ')
    digits = 1 if name == 'GiB' else 0
    return f'{max(0, done) / _BYTE_SCALES[name]:.{digits}f}/{number} {name}'


def format_bytes(size: int | None) -> str:
    """A byte size in binary units: ``512 B``, ``12 KiB``, ``340 MiB``, ``1.4 GiB``."""
    size = max(0, int(size or 0))
    if size < 1 << 10:
        return f'{size} B'
    # Pick the unit after rounding, so 1,048,575 bytes reads 1 MiB, not 1024 KiB.
    for unit, scale in (('KiB', 1 << 10), ('MiB', 1 << 20)):
        if round(size / scale) < 1 << 10:
            return f'{size / scale:.0f} {unit}'
    return f'{size / (1 << 30):.1f} GiB'


def format_duration_ms_with_seconds(raw: Any) -> str:
    """Render a millisecond duration in the largest human unit that fits.

    A raw millisecond count reads as noise past a few seconds ("2262000 ms"),
    so durations break down into ms / seconds / minutes / hours tiers.
    """
    if raw is None:
        return '?'
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return '?'
    if not math.isfinite(value) or value < 0:
        return '?'
    seconds = value / 1000.0
    if seconds < 1.0:
        return f'{value:.0f} ms'
    if seconds < 60.0:
        return f'{seconds:.1f}s'
    minutes, secs = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f'{minutes}m {secs:02d}s'
    hours, minutes = divmod(minutes, 60)
    return f'{hours}h {minutes:02d}m'
