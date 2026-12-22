"""Blocks whose rows share one label column: panels, checklists, distributions and plans under review."""
from __future__ import annotations

from daecore.term.capabilities import _resolve, glyph, style, term_width, use_unicode
from daecore.term.formatting import share
from daecore.term.output import emit_line, emit_text, is_terminal
from daecore.term.rendering import STATUS_MARKS, paragraph
from daecore.term.safety import safe_text
from daecore.term.styled_text import marked
from daecore.term.wrapping import visible_len, wrap_text


def _wrap_width(stream) -> int:
    """The columns to wrap to. A pipe has none, and :func:`wrap_text` then keeps each row whole."""
    return term_width(stream) if is_terminal(stream) else 0


# With less room than this for its detail, the aligned two-column layout would
# crush it into a few-character ribbon, so the detail stacks beneath its label.
_MIN_VALUE_WIDTH = 24


def _checklist_rows(row, *, margin: str, label_w: int, width: int, stream) -> list[str]:
    status, label, detail = row
    mark_ch, codes = STATUS_MARKS.get(status, ('·', ()))
    head = f'{margin}{style(glyph(mark_ch, stream), *codes, stream=stream)} '
    # Geometry: margin + mark + ' ' + padded label + '  ' before the detail.
    column = len(margin) + label_w + 4
    if detail and not (width and width - column < _MIN_VALUE_WIDTH):
        first, *rest = wrap_text(detail, width - column)
        padding = ' ' * (label_w - visible_len(label))
        return [f'{head}{label}{padding}  {marked(first, ("dim",), stream)}',
                *(' ' * column + marked(chunk, ('dim',), stream) for chunk in rest)]
    # Durable labels stay complete; only temporary live text may clip.
    first, *rest = wrap_text(label, max(1, width - len(margin) - 2) if width else 0)
    rows = [head + first, *(margin + '  ' + chunk for chunk in rest)]
    if detail:
        rows.extend(margin + '    ' + marked(chunk, ('dim',), stream)
                    for chunk in wrap_text(detail, max(1, width - len(margin) - 4)))
    return rows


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
    label_w = max(visible_len(label) for _, label, _ in norm)
    margin = ' ' * max(0, int(indent))
    width = _wrap_width(s)
    out = [line for row in norm
           for line in _checklist_rows(row, margin=margin, label_w=label_w, width=width, stream=s)]
    emit_text(s, '\n'.join(out) + '\n')


def _panel_field(row) -> tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """One row's label, value lines, value styles and label styles."""
    label, value, value_styles, label_styles = (*row, None, None)[:4]
    lines = value if isinstance(value, (list, tuple)) else (value,)
    return (safe_text(label), tuple(safe_text(line) for line in lines) or ('',),
            tuple(value_styles or ()), tuple(label_styles or ('dim',)))


def _panel_rows(field, *, label_w: int, width: int, stream) -> list[str]:
    label, lines, value_styles, label_styles = field
    prefix = '  ' + ' ' * (label_w - visible_len(label)) + label + '  '
    column = visible_len(prefix)
    if width and width - column < _MIN_VALUE_WIDTH:
        return [*('  ' + style(chunk, *label_styles, stream=stream) for chunk in wrap_text(label, width - 2)),
                *('    ' + marked(chunk, value_styles, stream)
                  for line in lines for chunk in wrap_text(line, width - 4))]
    first, *rest = [chunk for line in lines for chunk in wrap_text(line, width - column)]
    return [style(prefix, *label_styles, stream=stream) + marked(first, value_styles, stream),
            *(' ' * column + marked(chunk, value_styles, stream) for chunk in rest)]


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
    width = _wrap_width(s)
    fields = [_panel_field(row) for row in rows]
    label_w = max((visible_len(label) for label, *_ in fields), default=0)
    out = ['']
    for text, styles in ((title, title_styles), (subtitle, ('dim',))):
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
    label_w = max(visible_len(label) for label, _ in norm)
    count_w = max(len(f'{count:,}') for _, count in norm)
    out = ['', style(safe_text(title), 'bold', stream=s)]
    if subtitle:
        out.append(style(safe_text(subtitle), 'dim', stream=s))
    for label, count in norm:
        prefix = '  ' + ' ' * (label_w - visible_len(label)) + label + '  '
        out.append(style(prefix, 'dim', stream=s) + bar_cells(count, total, _DISTRIBUTION_CELLS, stream=s)
                   + f'  {share(count, total):>4}  {count:>{count_w},}')
    emit_text(s, '\n'.join(out) + '\n')
