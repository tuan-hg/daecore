"""Static rows: headers, steps, paragraphs, excerpts, notices and verdicts.

The outline register: a bold title, rows whose text starts in one column with
any mark in the margin before it, a verdict flush left after a blank line, and
hierarchy from weight and dimming alone. Colour
appears on the marks ✓ ✗ ▲ and on the words of a verdict that says a command
worked or failed; commands and versions are bold, metadata is dim, and ``fix:``
is italic. Success is quiet and anomalies carry a mark.
Everything here settles immediately; live rows belong to
:mod:`daecore.term.lifecycle` and :mod:`daecore.term.progress`.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar

from daecore.term.capabilities import _resolve, glyph, live_width, style, term_width
from daecore.term.formatting import fmt_secs
from daecore.term.live_region import _active_lifecycle_flow
from daecore.term.loader import LABEL_COLUMN
from daecore.term.output import emit_text, is_terminal
from daecore.term.safety import safe_text
from daecore.term.styled_text import (
    command,
    fix_lines,
    fix_text,
    marked,
    with_elapsed,
    with_reason,
)
from daecore.term.wrapping import visible_len, wrap_copy, wrap_row, wrap_text

STATUS_MARKS = {
    'ok': ('✓', ('green',)),
    'fail': ('✗', ('red',)),
    'warn': ('▲', ('yellow',)),   # caution: applicable-but-degraded, distinct from skip
    'skip': ('‒', ('dim',)),      # not-applicable: muted, not a caution color
    'info': ('·', ('dim',)),
}

_MARGIN = '  '
# A step's text starts where a running row's does, so nothing moves sideways when the step ends. What continues
# the text stands two deeper, so it never reads as a row of its own.
_TEXT = ' ' * LABEL_COLUMN
_CONTINUED = _TEXT + '  '


def status_mark(status: str, stream=None) -> str:
    """The uncolored mark ``step`` shows for ``status``, for log notes written without it."""
    return glyph(STATUS_MARKS[status][0], stream)


COMMAND_STARTED: ContextVar[float | None] = ContextVar('daecore_command_t0', default=None)


@contextmanager
def command_timing(started: float | None = None):
    """Scope flat-command elapsed metadata to one CLI dispatch, from ``started`` when it
    began earlier, such as in the install code that handed it over."""
    token = COMMAND_STARTED.set(time.monotonic() if started is None else started)
    try:
        yield
    finally:
        COMMAND_STARTED.reset(token)


def _align_right(left: str, right_part: str, stream, *, width: int) -> str:
    """Keep complete text and metadata inside a terminal; preserve piped rows.

    A row too long for the terminal wraps under its own text: continuation
    rows keep ``left``'s indent, so a wrapped title never falls to column 0.
    """
    gap = width - visible_len(left) - visible_len(right_part)
    if gap >= 2 or not is_terminal(stream):
        return f'{left}{" " * max(2, gap)}{right_part}'
    body = left.lstrip(' ')
    lead = left[:len(left) - len(body)]
    chunks = wrap_text(body, max(8, width - visible_len(lead)))
    rows = [lead + chunks[0], *(lead + chunk for chunk in chunks[1:])]
    gap = width - visible_len(rows[-1]) - visible_len(right_part)
    if gap >= 2:
        rows[-1] += ' ' * gap + right_part
    else:
        rows.extend(' ' * max(0, width - visible_len(row)) + row
                    for row in wrap_text(right_part, width))
    return '\n'.join(rows)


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
    emit_text(s, '\n' + line + '\n')


def section(title: str, *, stream=None) -> None:
    """A group heading inside a verb's output: a blank line, then the bold
    title at the margin, exactly like a :func:`panel` title.

    Rows beneath it are indented, so the unindented bold title separates the
    group without a mark or rule that could be read as one more row.
    """
    s = _resolve(stream)
    emit_text(s, '\n' + style(safe_text(title), 'bold', stream=s) + '\n')


def block(text: str, *, stream=None, styled: bool = False) -> None:
    """Emit a complete human-rendered block without adding terminal chrome.

    Use this for specialist renderers that already own their internal headings,
    blank lines, indentation, and status marks. The terminal boundary preserves
    that hierarchy and supplies a final newline. ``styled`` is reserved for
    text assembled from trusted renderer output; ordinary data is escaped.
    """
    s = _resolve(stream)
    rendered = str(text) if styled else safe_text(text)
    emit_text(s, rendered if rendered.endswith('\n') else rendered + '\n')


def _quoted_rows(line: str, width: int, *, preserve_whitespace: bool) -> list[str]:
    # Source indentation is evidence too. Keep it on continuation rows,
    # and retain interior spaces even when they fall at a wrap boundary.
    leading = line[:len(line) - len(line.lstrip(' '))] if preserve_whitespace else ''
    if len(leading) >= width:
        # No room remains for text. Soft-wrap the original line instead
        # of expanding it into one fully indented row per character.
        return [line]
    return [leading + row for row in wrap_text(line[len(leading):], width - len(leading),
                                               preserve_whitespace=preserve_whitespace)]


def paragraph(text: str, *, indent: int = 0, preserve_whitespace: bool = False, stream=None, styled: bool = False,
              copy: bool = False) -> None:
    """Wrap complete prose or quoted evidence; preserve lines through a pipe.

    ``copy`` marks Daecore's own text, whose backticked commands show bold and
    never break; quoted evidence never sets it, so its backticks stay as written.
    """
    s = _resolve(stream)
    width = max(1, term_width(s) - indent) if s.isatty() else 0
    if copy:
        rows = [marked(row, (), s) for line in safe_text(text).split('\n') for row in wrap_copy(line, width)]
    else:
        lines = (str(text) if styled else safe_text(text)).split('\n')
        rows = [row for line in lines for row in _quoted_rows(line, width, preserve_whitespace=preserve_whitespace)]
    margin = ' ' * indent
    emit_text(s, '\n'.join(margin + row for row in rows) + '\n')


def card_title(number: int, title: str, place: str | None = None, *, stream=None) -> None:
    """A blank line, then one result's number, its title and where it is. A place that does not fit beside the title
    gets its own line, so that it stays whole to copy."""
    s = _resolve(stream)
    head = f'{_MARGIN}{style(f"{number}. {safe_text(title)}", "bold", stream=s)}'
    hang = ' ' * (len(_MARGIN) + len(f'{number}. '))
    place = safe_text(place) if place else ''
    beside = head + style(f' {glyph("·", s)} {place}', 'dim', stream=s) if place else head
    if not is_terminal(s) or visible_len(beside) <= live_width(s):
        rows = [beside]
    else:
        rows = [wrap_row(head, live_width(s), hang=hang), *([hang + style(place, 'dim', stream=s)] if place else [])]
    emit_text(s, '\n' + '\n'.join(rows) + '\n')


def card_facts(identity: str, facts, *, indent: int, stream=None) -> None:
    """A result's id, then the facts about it, dim. The id is never broken, so that it stays whole to copy."""
    s = _resolve(stream)
    width = live_width(s) - indent if is_terminal(s) else 0
    first, dot = [identity], f' {glyph("·", s)} '
    if width and visible_len(identity) > width:
        rows = first + wrap_text(safe_text(dot.join(facts)), max(8, width))
    else:
        rows = wrap_text(safe_text(dot.join([*first, *facts])), width)
    emit_text(s, ''.join(f'{" " * indent}{style(row, "dim", stream=s)}\n' for row in rows))


def excerpt(text: str, *, max_lines: int, indent: int, complete: bool = True, stream=None) -> bool:
    """The start of quoted evidence as running text, at most ``max_lines`` rows of a terminal. A pipe has no rows, so it
    gets all of the text. Returns whether there is more, which `` …`` at the end shows."""
    s = _resolve(stream)
    width = max(8, live_width(s) - indent) if is_terminal(s) else 0
    rows = wrap_text(' '.join(safe_text(text).split()), width)
    more = len(rows) > max_lines or not complete
    shown = rows[:max_lines]
    if more:
        ending = f' {glyph("…", s)}'
        last = shown[-1]
        while width and ' ' in last and visible_len(last + ending) > width:
            last = last.rpartition(' ')[0]
        shown[-1] = last.rstrip(' .,;:') + ending
    if any(shown):
        emit_text(s, '\n'.join(' ' * indent + row for row in shown) + '\n')
    return more


def _step_head(status: str, label: str, stream) -> str:
    """A step's label, after its mark when it has one."""
    text = marked(label, (), stream)
    if status == 'ok':
        return _TEXT + text
    mark_ch, codes = STATUS_MARKS.get(status, ('·', ()))
    return f'{_MARGIN}{style(glyph(mark_ch, stream), *codes, stream=stream)} {text}'


def _reason_rows(head: str, detail: str | None, stream, *, keep_together: tuple[str, ...]) -> list[str]:
    """A step's row continued by its reason, which moves beneath the label when it does not fit."""
    inline = with_reason(head, detail, stream)
    if not is_terminal(stream):
        # Captured rows stay complete lines, as on a wide terminal.
        return [inline]
    width = live_width(stream)
    if not detail or visible_len(inline) <= width:
        return [wrap_row(inline, width, hang=_CONTINUED)]
    beneath = wrap_copy(detail, max(8, width - len(_CONTINUED)), keep_together=keep_together)
    return [wrap_row(head, width, hang=_CONTINUED), *(_CONTINUED + marked(chunk, (), stream) for chunk in beneath)]


def step_rows(status: str, label: str, *, detail: str | None = None, elapsed: str | None = None,
              keep_together: tuple[str, ...] = (), stream=None) -> list[str]:
    """A settled step as text: its row, then its reason beneath it when one row cannot hold both."""
    s = _resolve(stream)
    head = with_elapsed(_step_head(status, safe_text(label), s), safe_text(elapsed) if elapsed else '', s)
    return _reason_rows(head, safe_text(detail) if detail is not None else None, s, keep_together=keep_together)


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
    flow = _active_lifecycle_flow(s)
    routine = status in {'ok', 'info'} and not persistent and path is None and fix is None
    if flow is not None and routine:
        flow._show_transient(label, detail)
        return
    rows = step_rows(status, label, detail=detail, elapsed=elapsed, keep_together=keep_together, stream=s)
    if path:
        rows.append(_TEXT + style(safe_text(path), 'dim', stream=s))
    if fix:
        # One line, as typed: a command written without backticks must never break.
        rows.extend(fix_lines(fix, indent=_TEXT, stream=s))
    emit_text(s, '\n'.join(row.rstrip() for row in rows) + '\n')


def fix_hint(action: str, *, stream=None) -> None:
    """The next-action line, ``fix: <action>``, under the problem it closes.

    The one convention every ``✗``/``▲`` with a remedy follows: the error
    itself names the exact command, so dependency ordering and repair are
    taught by the output rather than by documentation.
    """
    s = _resolve(stream)
    emit_text(s, '\n'.join(fix_lines(action, indent=_TEXT, stream=s)) + '\n')


def next_steps(items, *, title: str = 'Next', stream=None) -> None:
    """The closing Next block, shown only when a command leaves a real next step.

    Each item is plain text or ``(text, command)``; a command follows its
    text as typed, bold on a colour terminal.
    """
    s = _resolve(stream)
    rows = ['', _MARGIN + style(safe_text(title), 'bold', stream=s)]
    for item in items:
        text, typed = item if isinstance(item, tuple) else (item, None)
        row = _MARGIN + '  ' + marked(safe_text(text), (), s)
        if typed:
            row += (' ' if text else '') + command(typed, stream=s)
        rows.append(row)
    emit_text(s, '\n'.join(rows) + '\n')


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
    emit_text(
        s,
        f'{_MARGIN}{mark} {style(safe_text(title), "bold", stream=s)}\n'
        f'{_MARGIN}  {marked(safe_text(detail), ("dim",), s)}\n'
        f'{_MARGIN}  {style(safe_text(action_label) + ":", "italic", stream=s)} '
        f'{fix_text(action, s)}\n',
    )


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
        started = COMMAND_STARTED.get()
        elapsed = fmt_secs(max(0.0, time.monotonic() - started)) if started else '0.0s'
    line = with_elapsed(verdict_line('partial' if ok is None else 'complete' if ok else 'failed', text, s),
                  safe_text(elapsed), s)
    room = 0
    if is_terminal(s):
        line = wrap_row(line, live_width(s), hang='  ')
        room = max(8, live_width(s) - 2)
    rows = ['', line, *('  ' + marked(chunk, ('dim',), s) for note in notes
                        for chunk in wrap_copy(safe_text(note), room))]
    emit_text(s, '\n'.join(rows) + '\n')


# Green stays plain: many terminals draw bold colours in a second shade, which for green is grey in
# some schemes and nearly invisible on light ones. Red is bold, because plain red is weak on dark ones.
VERDICT_MARKS = {
    'complete': ('✓', ('green',)),
    'partial': ('▲', ('yellow',)),
    'interrupted': ('‒', ('yellow',)),
    'failed': ('✗', ('bold', 'red')),
    'skip': ('‒', ('dim',)),
}
_COLOURED_WORDS = frozenset({'complete', 'failed'})


def verdict_line(outcome: str | None, text: str, stream) -> str:
    """A command's closing verdict, flush left: its mark, then its words, in the mark's colour when
    the command worked or failed and bold otherwise.

    ``outcome`` is complete | partial | interrupted | failed | skip, or None
    for a verdict that only reports, which carries no mark."""
    if outcome is None:
        return marked(safe_text(text), ('bold',), stream)
    mark_ch, codes = VERDICT_MARKS[outcome]
    words = marked(safe_text(text), codes if outcome in _COLOURED_WORDS else ('bold',), stream)
    return style(glyph(mark_ch, stream), *codes, stream=stream) + ' ' + words
