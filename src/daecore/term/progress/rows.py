"""Draw measured progress and running counts for terminals of different widths."""

from __future__ import annotations

import time

from daecore.term.capabilities import glyph, style, use_unicode
from daecore.term.formatting import fmt_secs, measured
from daecore.term.live_region import (
    _start_renderer,
)
from daecore.term.loader import LABEL_COLUMN, frame, working
from daecore.term.styled_text import with_elapsed
from daecore.term.tables import bar_cells
from daecore.term.wrapping import visible_len, wrap_row


def _bar_row(
    label: str,
    done: int,
    total: int,
    *,
    width: int,
    cells: int,
    prefix: str = ' ' * LABEL_COLUMN,
    eta: str = '',
    note: str = '',
    elapsed: str = '',
    counts: bool = True,
    unit: str | None = None,
    place: str = '',
    heading: tuple[str, str | None] | None = None,
    stream=None,
) -> str:
    """Wrap measured work, location and notes without dropping text."""
    dot = glyph('·', stream)
    pct = f'{done * 100 // total if total > 0 else 0}%'
    header = with_elapsed(working(label), elapsed, stream)
    header = with_elapsed(header, f'{eta} left' if eta else '', stream)
    meta = f'{measured(done, total, unit=unit)} {dot} {pct}' if counts else pct
    room = width - visible_len(prefix)
    extra = 0 if use_unicode(stream) else 2
    inline_cells = room - visible_len(header) - len(meta) - 4 - extra
    inline = inline_cells >= 6
    cells = max(6, min(cells, inline_cells if inline else room - len(meta) - 2 - extra))
    drawn = bar_cells(done, total, cells, stream=stream) + '  ' + style(meta, 'dim', stream=stream)
    lead = style(prefix, 'dim', stream=stream)

    def wrapped(text):
        return wrap_row(text, width, prefix=lead, hang=lead)

    rows = [wrapped(header + '  ' + drawn)] if inline else [wrapped(header), wrapped(drawn)]
    _trail(rows, (place, note), width, wrapped, stream)
    return _headed(heading, '\n'.join(rows), width, stream)


def _count_row(
    label: str,
    done: int,
    tally: str,
    *,
    width: int,
    mark: str,
    elapsed: str = '',
    place: str = '',
    note: str = '',
    heading: tuple[str, str | None] | None = None,
    stream=None,
) -> str:
    """Use the loader marker and a running count while the total is unknown."""
    body = with_elapsed(working(label), elapsed, stream)
    body += style(f' {glyph("·", stream)} {done:,} {tally}', 'dim', stream=stream)
    lead = style(' ' * (LABEL_COLUMN - visible_len(mark) - 1), 'dim', stream=stream) + mark + ' '
    hang = ' ' * LABEL_COLUMN
    rows = [wrap_row(body, width, prefix=lead, hang=hang)]
    _trail(
        rows,
        (place, note),
        width,
        lambda text: wrap_row(text, width, prefix=hang, hang=hang),
        stream,
    )
    return _headed(heading, '\n'.join(rows), width, stream)


def _trail(rows: list[str], texts, width: int, wrapped, stream) -> None:
    """Continue the last row with each dim text while it fits, otherwise on a row of its own."""
    for text in texts:
        if not text:
            continue
        if visible_len(rows[-1].split('\n')[-1]) + 2 + visible_len(text) <= width:
            rows[-1] += '  ' + style(text, 'dim', stream=stream)
        else:
            rows.append(wrapped(style(text, 'dim', stream=stream)))


def _headed(heading: tuple[str, str | None] | None, row: str, width: int, stream) -> str:
    """Put what the work is on, its title bold and detail dim, on the line above its row."""
    if heading is None:
        return row
    title, detail = heading
    line = '  ' + style(title, 'bold', stream=stream)
    if detail:
        line += style(f' {glyph("·", stream)} {detail}', 'dim', stream=stream)
    return wrap_row(line, width, hang='  ') + '\n' + row


def _start_rich_bar(
    stream,
    label: str,
    total: int,
    width: int,
    *,
    started: float,
    appear_at: float,
    counts: bool = True,
    unit: str | None = None,
    tally: str | None = None,
    heading: tuple[str, str | None] | None = None,
):
    """Only counting rows need animation. Measured bars repaint on changes."""
    from rich.progress import ProgressColumn
    from rich.text import Text

    from daecore.term._console import progress_for

    class _Row(ProgressColumn):
        def render(self, task):
            now = time.monotonic()
            if now < appear_at:
                return Text('')
            elapsed = fmt_secs(max(0.0, now - started))
            place, note = str(task.fields.get('place') or ''), str(task.fields.get('note') or '')
            if tally is not None:
                row = _count_row(
                    str(task.description),
                    int(task.fields.get('count') or 0),
                    tally,
                    width=rp.console.width,
                    mark=style(frame(now - appear_at, stream), 'bold', stream=stream),
                    elapsed=elapsed,
                    place=place,
                    note=note,
                    heading=heading,
                    stream=stream,
                )
            else:
                row = _bar_row(
                    str(task.description),
                    int(task.completed),
                    int(task.total or 0),
                    width=rp.console.width,
                    cells=width,
                    eta=str(task.fields.get('eta') or ''),
                    note=note,
                    place=place,
                    heading=heading,
                    elapsed=elapsed,
                    counts=counts,
                    unit=unit,
                    stream=stream,
                )
            return Text.from_ansi(row, no_wrap=True)

    rp = (
        progress_for(stream, _Row(), refresh_per_second=20)
        if tally is not None
        else progress_for(stream, _Row(), auto_refresh=False)
    )
    return _start_renderer(stream, rp, label, total=total, note='', eta='', place='', count=0)
