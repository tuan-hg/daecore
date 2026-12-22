"""Full-screen progress rendering, kept behind the terminal facade."""
from __future__ import annotations

from daecore.term._console import console_for
from daecore.term.capabilities import glyph
from daecore.term.formatting import fmt_secs, measured
from daecore.term.loader import frame, working
from daecore.term.tables import bar_cells
from daecore.term.wrapping import visible_len


def literal_transcript_line(line):
    """Retain literal child data without lending it terminal controls."""
    from rich.ansi import AnsiDecoder

    # Preserve non-CR/LF separators before Rich can strip them; decode supported
    # styling and escape any remaining ESC, including incomplete sequences.
    literal = ''.join(char if char.isprintable() or char == '\x1b'
                      else char.encode('unicode_escape').decode('ascii') for char in line)
    return AnsiDecoder().decode_line(literal).plain.replace('\x1b', r'\x1b')


def key_hints(hints, width):
    """The footer's key hints as styled fragments: each key in bold, its
    action dim, pairs joined by a dot and kept whole as the footer reflows."""
    fragments, used = [], 0
    for key, action in hints:
        size = visible_len(key) + 1 + visible_len(action)
        if used and used + 3 + size > width:
            fragments.append(('', '\n'))
            used = 0
        elif used:
            fragments.append(('class:dim', ' · '))
            used += 3
        fragments += [('class:key', key), ('class:dim', ' ' + action)]
        used += size
    return fragments


def step_line(steps, current, width):
    """The header: the flow's name, with its steps beside it when the row
    holds both and beneath it on a narrower terminal. The current step is
    bold, finished steps plain and later ones dim."""
    name = 'Daecore setup'
    trail = []
    for index, step in enumerate(steps):
        if trail:
            trail.append(('class:dim', ' · '))
        trail.append(('class:step' if index == current else '' if index < current else 'class:dim', step))
    size = sum(visible_len(text) for _style, text in trail)
    gap = width - 2 - len(name) - size
    if gap >= 2:
        return [('class:brand', '  ' + name), ('', ' ' * gap), *trail, ('', '\n')]
    return [('class:brand', '  ' + name), ('', '\n  '), *trail, ('', '\n')]


def progress_screen(stream, render):
    from rich.live import Live

    # Twenty repaints a second show each loader frame for the same time.
    return Live(console=console_for(stream, interactive=True), get_renderable=render,
                screen=True, refresh_per_second=20, redirect_stdout=False, redirect_stderr=False)


def progress_frame(*, title, elapsed, measured_work, activity, completed, height, stream, steps=None, total_elapsed=None):
    """Setup's full-screen progress, drawn with the shared rows: finished
    steps with their time, then the loader or the bar row for the step that
    is running. ``steps`` is ``(current, total)`` once the plan is approved,
    and ``total_elapsed`` the time since setup began."""
    from rich.console import Group
    from rich.layout import Layout
    from rich.text import Text

    dot = glyph('·', stream)
    place = [f'step {steps[0]} of {steps[1]}'] if steps else []
    if total_elapsed is not None:
        place.append(fmt_secs(total_elapsed))
    rows = [Text.assemble(('  Daecore setup', 'bold'), (f'   {f" {dot} ".join(place)}' if place else '', 'dim')), Text('')]
    visible = completed[-max(1, height - 10):]
    if len(visible) < len(completed):
        rows.append(Text(f'     {len(completed) - len(visible)} earlier steps completed', style='dim'))
    marks = {'failed': ('✗', 'red'), 'unfinished': ('▲', 'yellow')}
    for label, result, seconds in visible:
        took = (f' {dot} {fmt_secs(seconds)}', 'dim') if seconds is not None else ('', '')
        if result.status == 'ok':
            rows.append(Text.assemble(f'     {label}', took))
            continue
        mark, color = marks.get(result.status, ('‒', 'dim'))
        rows.append(Text.assemble('   ', (glyph(mark, stream), color), f' {label}', took))
        if result.note:
            rows.append(Text(f'       {result.note}', style='dim'))
    running = Text.assemble('  ', (frame(elapsed, stream), 'bold'), f' {working(title)}  ', (fmt_secs(elapsed), 'dim'))
    rows.append(running)
    if measured_work is not None:
        work = measured_work
        if work.heading is not None:
            heading, detail = work.heading
            rows.append(Text.assemble('     ', (heading, 'bold'), (f' {dot} {detail}' if detail else '', 'dim')))
        if work.total is None:
            row = Text.assemble(f'     {working(work.label)}', (f' {dot} {work.done or 0:,} {work.tally}', 'dim'))
        else:
            pct = work.done * 100 // work.total if work.total else 0
            row = Text.assemble(f'     {working(work.label)}  ',
                                Text.from_ansi(bar_cells(work.done, work.total, width=16, stream=stream)),
                                f'  {measured(work.done, work.total, unit=work.unit)} ', (f'{dot} {pct}%', 'dim'))
        for trail in (work.place, work.note):
            if trail:
                row.append(f'  {trail}', style='dim')
        rows.append(row)
    elif activity:
        rows.append(Text('     ' + f' {dot} '.join(str(item) for item in activity if item), style='dim'))
    layout = Layout()
    layout.split_column(Layout(Group(*rows)), Layout(
        Text.assemble('  ', ('ctrl-c', 'bold'), (' stops setup; finished steps are kept', 'dim')), size=3))
    return layout
