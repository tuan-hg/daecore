"""Static renderers: headers, steps, reports, summaries, panels, formatting.

The flat-minimal register — hierarchy from weight and dimming, quiet success,
anomalies carry glyphs. Everything here settles immediately; live rows belong
to :mod:`daecore.term.lifecycle` and :mod:`daecore.term.progress`, which this
module cooperates with through the live-region accessors.

Calls to ``term_width`` from this module resolve through the package
attribute at call time: tests patch ``term.term_width`` and the patched
verdict must flow into row geometry here.
"""
from __future__ import annotations

import errno
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from daecore.term.capabilities import _resolve, glyph, style, use_unicode
from daecore.term.live_region import (
    _active_lifecycle_rail,
    _resume_lifecycle_rail,
    _suspend_lifecycle_rail,
)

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


def _term_width(stream=None) -> int:
    """``term_width`` through the package attribute — patched in tests."""
    from daecore import term as _pkg

    return _pkg.term_width(stream)


def _row_width(stream) -> int:
    # ``term_width`` already applies the 24-column safety floor.  Do not
    # silently widen a genuinely narrow terminal: right-aligned metadata must
    # stay inside the operator's viewport.
    return min(_term_width(stream), _DESIGN_WIDTH)


def _visible_len(text: str) -> int:
    """Column count of ``text`` with SGR escape codes stripped."""
    return len(_ANSI_RE.sub('', text))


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


def _align_right(left: str, right_part: str, stream) -> str:
    """``left`` + spaces + ``right_part`` pinned at the row edge (≥2-space gap)."""
    gap = _row_width(stream) - _visible_len(left) - _visible_len(right_part)
    return f'{left}{" " * max(2, gap)}{right_part}'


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
    _emit_text(_resolve(stream), str(text).rstrip('\n') + '\n')


def header(title: str, subtitle: str | None = None, *, stream=None) -> None:
    """A blank line then a bold ``title`` with ``subtitle`` right-aligned dim.

    Flat-minimal register: hierarchy comes from weight and dimming alone — no
    accent mark, no border. The brand wordmark belongs to ``brand_banner`` (rare
    moments); everyday verbs stay typographic.
    """
    s = _resolve(stream)
    left = style(title, 'bold', stream=s)
    if subtitle:
        line = _align_right(left, style(subtitle, 'dim', stream=s), s)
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
    body = f'  {mark} ' + style(str(title), 'bold', stream=s)
    # One space between title and rule, and the row's final cell left unused —
    # a line that exactly fills the terminal can trigger an implicit auto-wrap
    # and cost a phantom blank row. Skip the rule when a narrow terminal leaves
    # no room for a recognizable line.
    rule_w = _row_width(s) - _visible_len(body) - 2
    rule = style(glyph('─', s) * rule_w, 'dim', stream=s) if rule_w >= 3 else ''
    _emit_text(s, '\n' + (f'{body} {rule}' if rule else body) + '\n')


def block(text: str, *, stream=None) -> None:
    """Emit a complete human-rendered block without adding terminal chrome.

    Use this for specialist renderers that already own their internal headings,
    blank lines, indentation, and status marks. The terminal boundary preserves
    that hierarchy byte-for-byte and only supplies a final newline when the
    rendered block does not already have one.
    """
    s = _resolve(stream)
    rendered = str(text)
    _emit_text(s, rendered if rendered.endswith('\n') else rendered + '\n')


def step(
    status: str,
    label: str,
    *,
    detail: str | None = None,
    elapsed: str | None = None,
    persistent: bool = False,
    stream=None,
) -> None:
    """One step line: success is quiet, anomalies carry a glyph.

    ``status`` is ok | fail | warn | skip | info. An ``ok`` line renders as
    plain text with no glyph — the verb's terminal verdict (``summary``)
    carries the one success mark. Every other status prefixes its mark.
    ``detail`` renders as a dim ``— reason`` after the label; ``elapsed``
    right-aligns dim at the row edge. Inside a lifecycle rail, routine
    ``ok``/``info`` events borrow the live row and disappear at the next
    event. Set ``persistent=True`` only for durable receipts, granted
    approvals, undo commands, and required recovery/next-action guidance.
    """
    s = _resolve(stream)
    rail = _active_lifecycle_rail(s)
    if rail is not None and status in {'ok', 'info'} and not persistent:
        rail._show_transient(label, detail)
        return
    if status == 'ok':
        body = f'  {label}'
    else:
        mark_ch, codes = _STATUS.get(status, ('·', ()))
        mark = style(glyph(mark_ch, s), *codes, stream=s)
        body = f'  {mark} {label}'
    if detail:
        body += ' ' + style(f'{glyph("—", s)} {detail}', 'dim', stream=s)
    line = _align_right(body, style(elapsed, 'dim', stream=s), s) if elapsed else body
    _emit_text(s, line.rstrip() + '\n')


def fix_hint(command: str, *, stream=None) -> None:
    """The next-action line: ``    fix: <command>`` — accent label, dim command.

    The one convention every ``✗``/``▲`` with a remedy follows: the error
    itself names the exact command, so dependency ordering and repair are
    taught by the output rather than by documentation.
    """
    s = _resolve(stream)
    _emit_text(
        s,
        '    ' + style('fix:', 'cyan', stream=s) + ' '
        + style(command, 'dim', stream=s) + '\n',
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
    The neutral diamond names the state, followed by one plain explanation and
    one exact recovery action.
    """
    s = _resolve(stream)
    mark = style(glyph('◇', s), 'cyan', stream=s)
    _emit_text(
        s,
        f'  {mark} {style(str(title), "bold", stream=s)}\n'
        f'    {style(str(detail), "dim", stream=s)}\n'
        f'    {style(str(action_label) + ":", "cyan", stream=s)} '
        f'{style(str(action), "dim", stream=s)}\n',
    )


def _wrap_text(text: str, width: int) -> list[str]:
    """Greedy word-wrap ``text`` to ``width`` visible columns.

    Breaks on spaces; a single token longer than ``width`` (a long path/URL) is
    hard-split so it still fits the column. Always returns at least one line.
    """
    if width <= 0 or len(text) <= width:
        return [text]
    lines: list[str] = []
    cur = ''
    for word in text.split(' '):
        while len(word) > width:
            if cur:
                lines.append(cur)
                cur = ''
            lines.append(word[:width])
            word = word[width:]
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= width:
            cur = f'{cur} {word}'
        else:
            lines.append(cur)
            cur = word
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
        (st, str(label), '' if detail is None else str(detail))
        for st, label, detail in rows
    ]
    if not norm:
        return
    margin = ' ' * max(0, int(indent))
    label_w = max(len(label) for _, label, _ in norm)
    try:
        is_tty = bool(s.isatty())
    except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
        is_tty = False
    # Geometry: margin + mark + ' ' + padded label + '  ' before the detail.
    value_col = label_w + len(margin) + 4
    cont_indent = ' ' * value_col
    tw = _term_width(s)
    # Below this much room for the detail, the aligned two-column layout would
    # crush it into a few-char ribbon (long labels eat the width on a narrow
    # terminal). Fall back to a stacked layout so it stays readable at ANY width.
    _MIN_VALUE_W = 24
    stacked = is_tty and (tw - value_col) < _MIN_VALUE_W
    out: list[str] = []
    for st, label, detail in norm:
        mark_ch, codes = _STATUS.get(st, ('·', ()))
        mark = style(glyph(mark_ch, s), *codes, stream=s)
        # A label that alone overflows a narrow terminal is clipped so the
        # status line never soft-wraps under the glyph.
        overflow = is_tty and len(margin) + 2 + len(label) > tw
        lbl = _truncate(label, tw - len(margin) - 2) if overflow else label
        if not detail:
            out.append(f'{margin}{mark} {lbl}')
            continue
        if stacked:
            # Status + label on one line; the detail wraps onto indented
            # continuation lines below — no crushed right column.
            out.append(f'{margin}{mark} {lbl}')
            stack_indent = margin + '    '
            vw = max(8, tw - len(stack_indent))
            out.extend(
                stack_indent + style(c, 'dim', stream=s)
                for c in _wrap_text(detail, vw)
            )
            continue
        head = f'{margin}{mark} {label.ljust(label_w)}  '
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
        mark = glyph('✔', s)
        codes = ('green', 'bold')
    else:
        mark = glyph('✗', s)
        codes = ('red', 'bold')
    body = style(f'{mark} {text}', *codes, stream=s)
    line = _align_right(body, style(elapsed, 'dim', stream=s), s)
    _emit_text(s, '\n' + line + '\n')


def _truncate(text: str, width: int, ell: str = '…') -> str:
    """Clip ``text`` to ``width`` visible columns, ellipsizing if it overflows."""
    if width <= 0:
        return ''
    if len(text) <= width:
        return text
    if width <= len(ell):
        return text[:width]
    return text[:width - len(ell)] + ell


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
    column; values clamp to the terminal width with ``…``.
    """
    s = _resolve(stream)
    ell = '…' if use_unicode(s) else '...'
    norm = [
        (str(r[0]), str(r[1]), tuple(r[2]) if len(r) >= 3 and r[2] else ())
        for r in rows
    ]
    label_w = max((len(k) for k, _, _ in norm), default=0)
    tw = _term_width(s)
    t = _truncate(str(title), max(8, tw - 1), ell)
    out = ['', style(t, *title_styles, stream=s)]
    for k, v, vstyles in norm:
        prefix = f'  {k.rjust(label_w)}  '
        v_clipped = _truncate(v, max(0, tw - len(prefix)), ell)
        out.append(
            style(prefix, *label_styles, stream=s)
            + (style(v_clipped, *vstyles, stream=s) if vstyles else v_clipped)
        )
    _emit_text(s, '\n'.join(out) + '\n')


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


def format_transfer_bytes(count: int | None) -> str:
    if not count:
        return '0 MiB'
    mib = count / (1 << 20)
    if mib >= 1024:
        return f'{mib / 1024:.1f} GiB'
    return f'{mib:.0f} MiB'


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
