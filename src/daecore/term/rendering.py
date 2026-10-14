"""Static renderers: headers, steps, reports, summaries, panels, formatting.

The flat-minimal register — hierarchy from weight and dimming, quiet success,
anomalies carry glyphs. Everything here settles immediately; live rows belong
to :mod:`daecore.term.lifecycle` and :mod:`daecore.term.progress`, which this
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

from daecore.term.capabilities import _resolve, glyph, style, term_width
from daecore.term.live_region import (
    _active_lifecycle_rail,
    _resume_lifecycle_rail,
    _suspend_lifecycle_rail,
)
from daecore.term.safety import safe_text

_ANSI_RE = re.compile('\x1b\\[[0-9;]*m')  # strip SGR codes when measuring width

_STATUS = {
    'ok': ('✓', ('green',)),
    'fail': ('✗', ('red',)),
    'warn': ('▲', ('yellow',)),   # caution: applicable-but-degraded, distinct from skip
    'skip': ('‒', ('dim',)),      # not-applicable: muted, not a caution color
    'info': ('·', ('cyan',)),
}


# The flat-minimal register aligns elapsed/context to a row edge: the real
# terminal width, capped so ultra-wide terminals don't strand the right column
# far from its line, floored so a garbage width never collapses the gap.
_DESIGN_WIDTH = 80
_COMMAND_T0: ContextVar[float | None] = ContextVar('daecore_command_t0', default=None)


@contextmanager
def command_timing():
    """Scope flat-command elapsed metadata to one CLI dispatch."""
    token = _COMMAND_T0.set(time.monotonic())
    try:
        yield
    finally:
        _COMMAND_T0.reset(token)


def _row_width(stream) -> int:
    # ``term_width`` already applies the 24-column safety floor.  Do not
    # silently widen a genuinely narrow terminal: right-aligned metadata must
    # stay inside the operator's viewport.
    return min(term_width(stream), _DESIGN_WIDTH)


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


def _align_right(
    left: str,
    right_part: str,
    stream,
    *,
    width: int | None = None,
    hang: str | None = None,
) -> str:
    """Keep complete text and metadata inside a terminal; preserve piped rows.

    A row too long for the terminal wraps under its own text: the first row
    keeps ``left``'s indent and continuation rows start with ``hang``
    (default: that same indent), so a wrapped problem never falls to column 0.
    """
    width = _row_width(stream) if width is None else width
    gap = width - _visible_len(left) - _visible_len(right_part)
    try:
        is_tty = bool(stream.isatty())
    except Exception:  # noqa: BLE001 - unknown streams retain full captured rows
        is_tty = False
    if gap >= 2 or not is_tty:
        return f'{left}{" " * max(2, gap)}{right_part}'
    body = left.lstrip(' ')
    lead = left[:len(left) - len(body)]
    hang = lead if hang is None else hang
    chunks = _wrap_text(body, max(8, width - max(_visible_len(lead), _visible_len(hang))))
    rows = [lead + chunks[0], *(hang + chunk for chunk in chunks[1:])]
    gap = width - _visible_len(rows[-1]) - _visible_len(right_part)
    if gap >= 2:
        rows[-1] += ' ' * gap + right_part
    else:
        rows.extend(' ' * max(0, width - _visible_len(row)) + row
                    for row in _wrap_text(right_part, width))
    return '\n'.join(rows)


def _row_prefix(stream) -> str:
    """The left margin every static row uses: the rail connector inside a
    lifecycle (live or captured), otherwise two spaces."""
    if _active_lifecycle_rail(stream) is None:
        return '  '
    return style(glyph('│', stream), 'dim', stream=stream) + '  '


def _rail_row_width(stream) -> int:
    """Row width inside a lifecycle rail: the terminal's final cell stays
    unused, because filling it can trigger Windows' implicit auto-wrap."""
    width = _row_width(stream)
    return width - 1 if _active_lifecycle_rail(stream) is not None else width


def _emit_text(stream, text: str) -> None:
    """Write ordinary terminal output above whichever renderer owns the row.

    Stderr carries only diagnostics, so a closed, broken or full stderr loses
    the text rather than failing the work that reported it. Other streams carry
    results, and their errors propagate.
    """
    from daecore.term.live_region import _active_live_renderer

    try:
        renderer = _active_live_renderer(stream)
        if renderer is not None:
            from rich.text import Text

            renderer.console.print(Text.from_ansi(text), end='', soft_wrap=True)
            return
        rail = _suspend_lifecycle_rail(stream)
        try:
            stream.write(text)
            _flush_terminal(stream)
        finally:
            _resume_lifecycle_rail(rail)
    except (OSError, ValueError):
        if stream is not sys.stderr:
            raise


def emit_line(text: str, *, stream=None) -> None:
    """Write one plain diagnostic line without corrupting a live rail row.

    The raw-print escape hatch for modules below the term renderers: a bare
    ``print`` to a stream hosting an animating rail lands ON the spinner row,
    and every repaint then drags a stale copy of the row behind it. This
    suspends the rail, writes exactly one newline-terminated line, and
    resumes. Behaves like a plain print when no rail is live.
    """
    _emit_text(_resolve(stream), safe_text(text).rstrip('\n') + '\n')


def header(title: str, subtitle: str | None = None, *, stream=None) -> None:
    """A blank line then a bold ``title`` with ``subtitle`` right-aligned dim.

    Flat-minimal register: hierarchy comes from weight and dimming alone — no
    accent mark, no border. The brand wordmark belongs to ``brand_banner`` (rare
    moments); everyday verbs stay typographic.
    """
    s = _resolve(stream)
    left = style(safe_text(title), 'bold', stream=s)
    if subtitle:
        line = _align_right(left, style(safe_text(subtitle), 'dim', stream=s), s)
    else:
        line = left
    _emit_text(s, '\n' + line + '\n')


def section(title: str, *, stream=None) -> None:
    """A group band inside a verb's output: blank line, accent ``◆``, bold
    title, then a dim rule to the row edge.

    The rule is what does the separating. A mark and a bold title alone put a
    small accent glyph two columns from the status glyphs of the rows beneath
    it (``◆ Index & retrieval`` above ``▲ ingestion report``), and at a glance
    the header reads as one more checklist row — worst on the ASCII tier,
    where both collapse to punctuation (``*`` and ``!``). A line spanning the
    row cannot be mistaken for a row at any tier, so the header becomes a band
    the eye skips to instead of an item it has to parse.
    """
    s = _resolve(stream)
    mark = style(glyph('◆', s), 'cyan', stream=s)
    body = f'  {mark} ' + style(safe_text(title), 'bold', stream=s)
    # One space between title and rule, and the row's final cell left unused —
    # a line that exactly fills the terminal can trigger an implicit auto-wrap
    # and cost a phantom blank row. Skip the rule when a narrow terminal leaves
    # no room for a recognizable line.
    rule_w = _row_width(s) - _visible_len(body) - 2
    rule = style(glyph('─', s) * rule_w, 'dim', stream=s) if rule_w >= 3 else ''
    _emit_text(s, '\n' + (f'{body} {rule}' if rule else body) + '\n')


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


def paragraph(text: str, *, indent: int = 0, preserve_whitespace: bool = False, stream=None, styled: bool = False) -> None:
    """Wrap complete prose or quoted evidence; preserve lines through a pipe."""
    s = _resolve(stream)
    margin = ' ' * indent
    width = max(1, term_width(s) - indent) if s.isatty() else 0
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
        lines.extend(margin + leading + row for row in _wrap_text(body, available, preserve_whitespace=preserve_whitespace))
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
    stream=None,
) -> None:
    """One step row: success is quiet, anomalies carry a mark.

    ``status`` is ok | fail | warn | skip | info. An ``ok`` row is plain text
    with no mark — the verdict carries the one success mark. ``detail`` sits
    after the label as a dim ``— reason`` when it fits the row; otherwise it
    moves beneath the label as a plain sentence. ``path`` follows on its own
    unbroken line so it copies cleanly, and ``fix`` closes the problem with
    one ``fix:`` line. Inside a lifecycle rail every row keeps the rail's
    ``│`` connector, and routine ``ok``/``info`` events borrow the live row
    instead. Set ``persistent=True`` only for durable receipts, granted
    approvals, undo commands, and required recovery/next-action guidance.
    """
    s = _resolve(stream)
    label = safe_text(label)
    detail = safe_text(detail) if detail is not None else None
    elapsed = safe_text(elapsed) if elapsed is not None else None
    rail = _active_lifecycle_rail(s)
    if rail is not None and status in {'ok', 'info'} and not persistent and path is None and fix is None:
        rail._show_transient(label, detail)
        return
    prefix = _row_prefix(s)
    if status == 'ok':
        head = prefix + label
        indent = prefix
    else:
        mark_ch, codes = _STATUS.get(status, ('·', ()))
        head = f'{prefix}{style(glyph(mark_ch, s), *codes, stream=s)} {label}'
        indent = prefix + '  '
    width = _rail_row_width(s)
    try:
        tty = bool(s.isatty())
    except Exception:  # noqa: BLE001 - unknown streams keep complete rows
        tty = False
    beneath: list[str] = []
    if detail:
        inline = head + ' ' + style(f'{glyph("—", s)} {detail}', 'dim', stream=s)
        room = width - (_visible_len(elapsed) + 2 if elapsed else 0)
        # Captured rows stay complete lines, as on a wide terminal; only a
        # terminal moves a long reason beneath its label.
        if not tty or _visible_len(inline) <= room:
            head = inline
        else:
            avail = max(8, width - _visible_len(indent))
            beneath.extend(indent + chunk for chunk in _wrap_text(detail, avail))
    rows = [_align_right(head, style(elapsed, 'dim', stream=s), s, width=width, hang=indent) if elapsed else head]
    rows.extend(beneath)
    if path:
        rows.append(indent + style(safe_text(path), 'dim', stream=s))
    if fix:
        rows.append(indent + style('fix:', 'cyan', stream=s) + ' ' + style(safe_text(fix), 'dim', stream=s))
    _emit_text(s, '\n'.join(row.rstrip() for row in rows) + '\n')


def fix_hint(command: str, *, stream=None) -> None:
    """The next-action line: ``fix: <command>`` under the problem it closes —
    accent label, dim command, indented to the problem's text and kept inside
    an active lifecycle rail.

    The one convention every ``✗``/``▲`` with a remedy follows: the error
    itself names the exact command, so dependency ordering and repair are
    taught by the output rather than by documentation.
    """
    s = _resolve(stream)
    _emit_text(
        s,
        _row_prefix(s) + '  ' + style('fix:', 'cyan', stream=s) + ' '
        + style(safe_text(command), 'dim', stream=s) + '\n',
    )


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
    mark = style(glyph('·', s), 'cyan', stream=s)
    _emit_text(
        s,
        f'  {mark} {style(safe_text(title), "bold", stream=s)}\n'
        f'    {style(safe_text(detail), "dim", stream=s)}\n'
        f'    {style(safe_text(action_label) + ":", "cyan", stream=s)} '
        f'{style(safe_text(action), "dim", stream=s)}\n',
    )


def _wrap_text(text: str, width: int, *, preserve_whitespace: bool = False) -> list[str]:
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
    # Inside a lifecycle rail every row keeps the connector, like step rows.
    connector = style(glyph('│', s), 'dim', stream=s) if _active_lifecycle_rail(s) is not None else ''
    margin = connector + ' ' * max(0, int(indent))
    margin_w = _visible_len(margin)
    label_w = max(_visible_len(label) for _, label, _ in norm)
    try:
        is_tty = bool(s.isatty())
    except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
        is_tty = False
    # Geometry: margin + mark + ' ' + padded label + '  ' before the detail.
    value_col = label_w + margin_w + 4
    cont_indent = connector + ' ' * (value_col - _visible_len(connector))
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
            labels = _wrap_text(label, max(1, tw - margin_w - 2)) if is_tty else [label]
            out.append(f'{margin}{mark} {labels[0]}')
            out.extend(margin + '  ' + chunk for chunk in labels[1:])
            if not detail:
                continue
            stack_indent = margin + '    '
            vw = max(1, tw - _visible_len(stack_indent))
            out.extend(
                stack_indent + style(c, 'dim', stream=s)
                for c in _wrap_text(detail, vw)
            )
            continue
        padding = ' ' * (label_w - _visible_len(label))
        head = f'{margin}{mark} {label}{padding}  '
        value_w = max(16, tw - value_col) if is_tty else 0
        chunks = _wrap_text(detail, value_w) if value_w else [detail]
        out.append(head + style(chunks[0], 'dim', stream=s))
        out.extend(cont_indent + style(c, 'dim', stream=s) for c in chunks[1:])
    _emit_text(s, '\n'.join(out) + '\n')


def summary(
    text: str,
    *,
    elapsed: str | None = None,
    ok: bool | None = True,
    stream=None,
) -> None:
    """Render one terminal verdict with a right-aligned elapsed time.

    ``True`` is success, ``False`` is failure, and ``None`` is attention. The
    tri-state keeps a warning-only command from ending with a contradictory
    failure mark.
    """
    s = _resolve(stream)
    if elapsed is None:
        started = _COMMAND_T0.get()
        elapsed = _fmt_secs(max(0.0, time.monotonic() - started)) if started else '0.0s'
    if ok is None:
        mark = glyph('▲', s)
        codes = ('yellow', 'bold')
    elif ok:
        mark = glyph('✓', s)
        codes = ('green', 'bold')
    else:
        mark = glyph('✗', s)
        codes = ('red', 'bold')
    body = style(f'{mark} {safe_text(text)}', *codes, stream=s)
    line = _align_right(body, style(safe_text(elapsed), 'dim', stream=s), s)
    _emit_text(s, '\n' + line + '\n')


def _truncate(text: str, width: int, ell: str = '…') -> str:
    """Clip plain text by terminal cells, retaining combining marks with their base."""
    if width <= 0:
        return ''
    if _visible_len(text) <= width:
        return text
    suffix = ell if width > _visible_len(ell) else ''
    budget = width - _visible_len(suffix)
    cells = 0
    for index, char in enumerate(text):
        cells += _cell_width(char)
        if cells > budget:
            return text[:index] + suffix
    return text


def panel(
    title: str,
    rows,
    *,
    title_styles=('bold',),
    label_styles=('dim',),
    stream=None,
) -> None:
    """A flat titled block: a bold title, then aligned ``label  value`` rows.

    The box border is retired (flat-minimal register) — hierarchy comes from
    weight and dimming. Each row is ``(label, value)`` or ``(label, value,
    value_styles)``; the third element colors just that value (e.g. green
    ``ready`` / red ``down``). Labels render dim and right-align to one
    column. Narrow terminals wrap or stack complete fields; pipes keep full rows.
    """
    s = _resolve(stream)
    norm = [
        (safe_text(r[0]), safe_text(r[1]), tuple(r[2]) if len(r) >= 3 and r[2] else ())
        for r in rows
    ]
    label_w = max((_visible_len(k) for k, _, _ in norm), default=0)
    tw = term_width(s)
    rail = _active_lifecycle_rail(s)
    connector = style(glyph('│', s), 'dim', stream=s) + '  ' if rail is not None else ''
    tw -= _visible_len(connector)
    try:
        is_tty = bool(s.isatty())
    except Exception:  # noqa: BLE001 - unknown streams keep complete captured rows
        is_tty = False
    titles = (_wrap_text(safe_text(title), tw - 1) if is_tty else [safe_text(title)]) if title else []
    out = ['', *(style(t, *title_styles, stream=s) for t in titles)]
    for k, v, vstyles in norm:
        prefix = '  ' + ' ' * (label_w - _visible_len(k)) + k + '  '
        prefix_width = _visible_len(prefix)
        if is_tty and tw - prefix_width < 24:
            out.extend('  ' + style(chunk, *label_styles, stream=s)
                       for chunk in _wrap_text(k, tw - 2))
            out.extend('    ' + style(chunk, *vstyles, stream=s)
                       for chunk in _wrap_text(v, tw - 4))
        else:
            values = _wrap_text(v, tw - prefix_width) if is_tty else [v]
            out.append(style(prefix, *label_styles, stream=s) + style(values[0], *vstyles, stream=s))
            out.extend(' ' * prefix_width + style(chunk, *vstyles, stream=s) for chunk in values[1:])
    _emit_text(s, '\n'.join(connector + line for line in out) + '\n')


def _fmt_secs(seconds: float) -> str:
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


def count(value: int, noun: str, plural: str | None = None) -> str:
    """A counted noun with thousands separators: ``1 chunk``, ``4,753 chunks``."""
    return f'{value:,} {noun if value == 1 else plural or noun + "s"}'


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


def format_duration_ms_with_seconds(raw: Any, *, placeholder: str = '?') -> str:
    """Render a millisecond duration in the largest human unit that fits.

    A raw millisecond count reads as noise past a few seconds ("2262000 ms"),
    so durations break down into ms / seconds / minutes / hours tiers.
    """
    if raw is None:
        return placeholder
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return placeholder
    if not math.isfinite(value) or value < 0:
        return placeholder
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
