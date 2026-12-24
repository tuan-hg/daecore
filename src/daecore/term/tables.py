"""Blocks whose rows share one label column: panels, distributions and plans under review."""
from __future__ import annotations

from daecore.term.capabilities import _resolve, style, term_width, use_unicode
from daecore.term.formatting import share
from daecore.term.output import emit_line, emit_text, is_terminal
from daecore.term.rendering import paragraph
from daecore.term.safety import safe_text
from daecore.term.styled_text import marked
from daecore.term.wrapping import visible_len, wrap_text


def _wrap_width(stream) -> int:
    """The columns to wrap to. A pipe has none, and :func:`wrap_text` then keeps each row whole."""
    return term_width(stream) if is_terminal(stream) else 0


# With less room than this for its detail, the aligned two-column layout would
# crush it into a few-character ribbon, so the detail stacks beneath its label.
_MIN_VALUE_WIDTH = 20
# The label column that the titled blocks of a screen share, so that they line up: as wide as ``Agent connections``.
_SCREEN_LABELS = 17


def _label_column(labels, *, width: int, titled: bool = True, others=()) -> int:
    """How wide a block's labels stand: its widest one, or the column it shares with the screen's other titled blocks,
    whose own labels can be ``others``, when there is room for that."""
    widest = max(map(visible_len, labels), default=0)
    shared = max(widest, _SCREEN_LABELS, *(visible_len(safe_text(label)) for label in others))
    roomy = not width or width >= shared + 4 + _MIN_VALUE_WIDTH
    return shared if titled and roomy else widest


def _panel_field(row) -> tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """One row's label, value lines, value styles and label styles."""
    label, value, value_styles, label_styles = (*row, None, None)[:4]
    lines = value if isinstance(value, (list, tuple)) else (value,)
    return (safe_text(label), tuple(safe_text(line) for line in lines) or ('',),
            tuple(value_styles or ()), tuple(label_styles or ('dim',)))


def _panel_rows(field, *, label_w: int, width: int, stream) -> list[str]:
    label, lines, value_styles, label_styles = field
    prefix = '  ' + label + ' ' * (label_w - visible_len(label)) + '  '
    column = visible_len(prefix)
    if width and width - column < _MIN_VALUE_WIDTH:
        return [*('  ' + style(chunk, *label_styles, stream=stream) for chunk in wrap_text(label, width - 2)),
                *('    ' + marked(chunk, value_styles, stream)
                  for line in lines for chunk in wrap_text(line, width - 4))]
    first, *rest = [chunk for line in lines for chunk in wrap_text(line, width - column)]
    return [style(prefix, *label_styles, stream=stream) + marked(first, value_styles, stream),
            *(' ' * column + marked(chunk, value_styles, stream) for chunk in rest)]


def panel(title: str, rows, *, subtitle: str | None = None, aligned_with=(), stream=None) -> None:
    """A flat block of aligned ``label  value`` rows beneath a bold ``title`` and a dim ``subtitle``.

    Labels stand at the left, in one column that every titled block of a screen shares. A screen whose
    labels are names, which can be longer, passes all of them as ``aligned_with``. Each row
    is ``(label, value)``, ``(label, value, value_styles)`` or ``(label, value, value_styles,
    label_styles)``; the last replaces the dim label, as for a bold total. A value that is a
    sequence of lines puts each line beneath the first, as a list of folders reads. Narrow
    terminals wrap or stack complete fields; pipes keep full rows.
    """
    s = _resolve(stream)
    width = _wrap_width(s)
    fields = [_panel_field(row) for row in rows]
    label_w = _label_column([label for label, *_ in fields], width=width, titled=bool(title), others=aligned_with)
    out = ['']
    for text, styles in ((title, ('bold',)), (subtitle, ('dim',))):
        if text:
            out.extend(style(row, *styles, stream=s) for row in wrap_text(safe_text(text), width - 1))
    for field in fields:
        out.extend(_panel_rows(field, label_w=label_w, width=width, stream=s))
    emit_text(s, '\n'.join(out) + '\n')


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


def bar_cells(done: int, total: int, width: int, *, stream=None) -> str:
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


def distribution(title: str, rows, *, total: int, stream=None) -> None:
    """A titled share of a whole: each part's bar cells, percentage and count.

    ``rows`` holds ``(label, count)`` pairs in display order and ``total`` is
    the whole they share. Labels stand in a :func:`panel`'s column.
    """
    s = _resolve(stream)
    norm = [(safe_text(label), int(count)) for label, count in rows]
    if not norm:
        return
    label_w = _label_column([label for label, _ in norm], width=_wrap_width(s))
    count_w = max(len(f'{count:,}') for _, count in norm)
    out = ['', style(safe_text(title), 'bold', stream=s)]
    for label, count in norm:
        prefix = '  ' + label + ' ' * (label_w - visible_len(label)) + '  '
        out.append(style(prefix, 'dim', stream=s) + bar_cells(count, total, _DISTRIBUTION_CELLS, stream=s)
                   + f'  {share(count, total):>4}  {count:>{count_w},}')
    emit_text(s, '\n'.join(out) + '\n')
