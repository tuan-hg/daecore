"""Full-screen progress rendering, kept behind the terminal facade."""
from __future__ import annotations

from daecore.term._console import console_for
from daecore.term.capabilities import glyph, use_unicode
from daecore.term.progress import _bar
from daecore.term.rendering import _fmt_secs, _visible_len


def literal_transcript_line(line):
    """Retain literal child data without lending it terminal controls."""
    from rich.ansi import AnsiDecoder

    # Preserve non-CR/LF separators before Rich can strip them; decode supported
    # styling and escape any remaining ESC, including incomplete sequences.
    literal = ''.join(char if char.isprintable() or char == '\x1b'
                      else char.encode('unicode_escape').decode('ascii') for char in line)
    return AnsiDecoder().decode_line(literal).plain.replace('\x1b', r'\x1b')


def key_hints(hints, width):
    """Keep each key/action pair intact as the footer reflows."""
    rows = ['']
    for hint in hints:
        joined = rows[-1] + (' · ' if rows[-1] else '') + hint
        if rows[-1] and _visible_len(joined) > width:
            rows.append(hint)
        else:
            rows[-1] = joined
    return '\n'.join(rows)


def progress_screen(stream, render):
    from rich.live import Live

    return Live(console=console_for(stream, interactive=True), get_renderable=render,
                screen=True, refresh_per_second=4, redirect_stdout=False, redirect_stderr=False)


def progress_frame(*, title, elapsed, measured, activity, completed, height, stream, output=()):
    """Setup's full-screen progress, drawn with the shared rows: the loader,
    the bar row, quiet completed steps and the shared problem marks."""
    from rich.console import Group
    from rich.layout import Layout
    from rich.spinner import Spinner
    from rich.text import Text

    dot = glyph('·', stream)
    rows = [Text(f'D A E C {glyph("◉", stream)} R E', style='bold cyan'), Text(''),
            Spinner('circleHalves' if use_unicode(stream) else 'line',
                    text=Text.assemble(f'{title}...  ', (_fmt_secs(elapsed), 'dim')), style='cyan', speed=0.4)]
    if measured is not None:
        label, done, total, note = measured
        pct = done * 100 // total if total else 0
        row = Text.assemble(f'{label}  ', Text.from_ansi(_bar(done, total, width=16, stream=stream)),
                            f'  {done:,} / {total:,} ', (f'{dot} {pct}%', 'dim'))
        if note:
            row.append(f'  {note}', style='dim')
        rows.append(row)
    elif activity:
        rows.append(Text(f' {dot} '.join(str(item) for item in activity if item), style='dim'))
    rows.extend(Text(line, no_wrap=True, overflow='ellipsis') for line in output)
    rows.append(Text(''))
    visible = completed[-max(1, height - 12):]
    if len(visible) < len(completed):
        rows.append(Text(f'{len(completed) - len(visible)} earlier steps completed', style='dim'))
    marks = {'failed': ('✗', 'red'), 'unfinished': ('▲', 'yellow')}
    for label, result in visible:
        if result.status == 'ok':
            rows.append(Text(label))
            continue
        mark, color = marks.get(result.status, ('‒', 'dim'))
        rows.append(Text.assemble((glyph(mark, stream), color), f' {label}'))
        if result.note:
            rows.append(Text(f'  {result.note}', style='dim'))
    layout = Layout()
    layout.split_column(Layout(Group(*rows)), Layout(
        Text('Ctrl-C stops installation; completed work is retained.', style='dim'), size=3))
    return layout
