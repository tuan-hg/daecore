"""Render the README's retained local observations through the terminal facade.

Run with the development Python and PYTHONPATH=src. This reads only the reviewed
example.json and writes SVG/HTML artwork; no product command or store is opened.
Render each HTML at its declared viewport, at device scale 2, to make the PNG.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from rich.cells import cell_len
from rich.console import Console
from rich.terminal_theme import TerminalTheme
from rich.text import Text

from daecore import term
from daecore.term.progress import _bar_row
from daecore.term.rendering import _wrap_row

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'assets' / 'terminal'
FRAMES = ROOT / 'eval' / 'private' / 'readme-terminal' / 'output' / 'playwright'
# Arms each box-drawing glyph extends to its cell edges: up, right, down, left.
BOX_ARMS = {
    '─': (0, 1, 0, 1), '│': (1, 0, 1, 0), '┌': (0, 1, 1, 0), '┐': (0, 0, 1, 1),
    '└': (1, 1, 0, 0), '┘': (1, 0, 0, 1), '├': (1, 1, 1, 0), '┤': (1, 0, 1, 1),
    '┬': (0, 1, 1, 1), '┴': (1, 1, 0, 1),
}


class Terminal(io.StringIO):
    encoding = 'utf-8'

    def isatty(self):
        return True


def render_frames(sample: dict, name: str, columns: int) -> list[tuple[str, int]]:
    """Illustrate a condensed command flow with recorded counts, omitting timing."""
    stream = Terminal()
    command = 'daecore add "C:/projects/cedar"' if name == 'ingestion' else 'daecore status'
    frames = [(term.style('$ ' + command[:index] + '▍', 'cyan', stream=stream),
               500 if index == 0 else 60) for index in range(len(command) + 1)]
    prompt = term.style('$ ' + command + '\n\n', 'cyan', stream=stream)
    with patch.dict(os.environ, {'COLUMNS': str(columns), 'FORCE_COLOR': '1', 'NO_COLOR': ''}):
        if name == 'ingestion':
            row = sample['ingestion']
            # A historical rebuild is not a first-add benchmark. Keep timing
            # out of this illustration rather than inventing a faster result.
            with patch('daecore.term.lifecycle._fmt_secs', return_value=''):
                flow = term.lifecycle(r'Adding C:\projects\cedar', stream=stream)
                # Freeze animation only; the actual rail owns receipts and wrapping.
                flow._live = False
                with flow:
                    flow.stage('preflight', 'Resolving workspace intake')
                    prefix = prompt + stream.getvalue()
                    for index in range(12):
                        mark = '◐◓◑◒'[index % 4]
                        loading = _wrap_row(
                            'detecting relevant files (cedar)',
                            columns - 2, prefix=term.style(f'│ {mark} ', 'cyan', stream=stream),
                            hang='│   ')
                        frames.append((prefix + loading, 200))
                    # The real add command resolves admission before the plan
                    # and approval. Keep the reviewed document count visible.
                    term.panel('Workspace', [('workspace', 'cedar'),
                                             ('root', r'C:\projects\cedar'),
                                             ('documents', f"{row['admitted_files']:,}")], stream=stream)
                    question = "Register 'cedar' and build its corpus? [y/N] "
                    frames.append((prompt + stream.getvalue() + question + '▍', 1100))
                    frames.append((prompt + stream.getvalue() + question + 'y', 400))
                    stream.write(question + 'y\n')
                    flow.stage('approval', 'Approval', detail='interactive confirmation')
                    flow.approval_granted(detail='interactive approval granted')
                    flow.stage('apply', 'Adding workspace', settled='Workspace registered')
                    flow.stage('verify', 'Indexing workspace files', settled='Workspace files indexed')
                    prefix = prompt + stream.getvalue()
                    for mark in '◐◓◑◒':
                        loading = _wrap_row(
                            'Reading workspace files', columns - 2,
                            prefix=term.style(f'│ {mark} ', 'cyan', stream=stream), hang='│   ')
                        frames.append((prefix + loading, 180))
                    for label, total in (
                        ('Classifying sections', row['sections']),
                        ('Embedding texts', row['texts']),
                    ):
                        for index in range(13):
                            ratio = index / 12
                            frame = _bar_row(label, round(total * ratio), total,
                                             width=columns - 2, cells=24, prefix='│ ',
                                             stream=stream)
                            frames.append((prefix + frame, 150))
                    flow.finish('ready', title='Workspace ready',
                                detail=f"{row['chunks']:,} chunks in workspace 'cedar'")
            frames.append((prompt + stream.getvalue().rstrip(), 3500))
        else:
            frames.append((prompt.rstrip(), 180))
            for block in sample['status_panels']:
                term.panel(block['title'], block['rows'], stream=stream)
                frames.append((prompt + stream.getvalue().lstrip('\n').rstrip(), 450))
            frames[-1] = (frames[-1][0], 4500)
    return frames


def render_scope(columns: int) -> str:
    """Draw which memory and documents agents search, on the examples' terminal grid."""
    stream = Terminal()
    narrow = columns < 60
    # A one-cell margin each side: a full-width row would wrap, as in a terminal.
    width = columns - 2
    grid = [[(' ', ())] * width for _ in range(17 if narrow else 12)]

    def put(row, col, text, *styles):
        for offset, char in enumerate(text):
            grid[row][col + offset] = (char, styles)

    def section(row, col, title, note, items):
        put(row, col, title, 'bold')
        put(row + 1, col, note, 'dim')
        for offset, (label, value) in enumerate(items, start=3):
            put(row + offset, col, label.rjust(8), 'dim')
            put(row + offset, col + 10, value)

    def border(row, left, right, joins):
        put(row, 0, left + '─' * (width - 2) + right, 'dim')
        for col, char in joins:
            put(row, col, char, 'dim')

    memory = ('Shared memory', 'available in every workspace',
              (('saved', 'decisions and lessons'), ('imported', 'Claude Code and Codex')))
    documents = ('Workspace documents', "scoped by the agent's workspace",
                 (('website', 'guides and plans'), ('library', 'specs and notes')))
    middle = (width - 1) // 2
    if narrow:
        col = 0
        for index, agent in enumerate(('Claude Code', 'Codex', 'Cursor', 'others')):
            if index:
                put(0, col, ' · ', 'dim')
                col += 3
            put(0, col, agent, 'bold')
            col += len(agent)
        put(1, middle, '│', 'dim')
    else:
        drops = (middle - 28, middle - 9, middle + 10, middle + 29)
        for center, agent in zip(drops, ('Claude Code', 'Codex', 'Cursor', 'other MCP agents'), strict=True):
            put(0, center - len(agent) // 2, agent, 'bold')
            put(1, center, '│', 'dim')
        put(2, drops[0], '└' + '─' * (drops[-1] - drops[0] - 1) + '┘', 'dim')
        for center in drops[1:-1]:
            put(2, center, '┴', 'dim')
        put(2, middle, '┬', 'dim')
    top = 2 if narrow else 3
    border(top, '┌', '┐', [(middle, '┴')])
    put(top + 1, 2, f'D A E C {term.glyph("◈", stream)} R E', 'cyan', 'bold')
    put(top + 1, width - 17, 'on your machine', 'dim')
    for row in range(top + 1, len(grid) - 1):
        put(row, 0, '│', 'dim')
        put(row, width - 1, '│', 'dim')
    if narrow:
        border(top + 2, '├', '┤', [])
        section(top + 3, 2, *memory)
        border(top + 8, '├', '┤', [])
        section(top + 9, 2, *documents)
        border(top + 14, '└', '┘', [])
    else:
        border(top + 2, '├', '┤', [(middle, '┬')])
        section(top + 3, 2, *memory)
        section(top + 3, middle + 2, *documents)
        for row in range(top + 3, top + 8):
            put(row, middle, '│', 'dim')
        border(top + 8, '└', '┘', [(middle, '┴')])
    lines = []
    for row in grid:
        runs = []
        for char, styles in row:
            if runs and runs[-1][1] == styles:
                runs[-1][0] += char
            else:
                runs.append([char, styles])
        lines.append(' ' + ''.join(term.style(text, *styles, stream=stream) for text, styles in runs).rstrip())
    return '\n'.join(lines)


def export_frame(frame: str, columns: int, rows: int, theme, title: str, *, dim_color: str | None) -> str:
    console = Console(file=io.StringIO(), record=True, width=columns, height=1000,
                      force_terminal=True, color_system='truecolor', legacy_windows=False, _environ={})
    text = Text.from_ansi(frame)
    if dim_color:
        for span in list(text.spans):
            if console.get_style(span.style).dim:
                text.stylize(f'not dim {dim_color}', span.start, span.end)
    rendered_rows = len(console.render_lines(text, pad=False))
    console.print(text)
    console.print('\n' * max(0, rows - rendered_rows), end='')
    svg = console.export_svg(title=title, theme=theme, clear=False, font_aspect_ratio=0.55)
    svg = re.sub(r'@font-face\s*\{.*?\}', '', svg, flags=re.S)
    svg = svg.replace('Fira Code, monospace', 'Consolas, "Liberation Mono", monospace')
    return re.sub(r'<circle[^>]*/>', '', svg)


def fixed_cells(svg: str, height: float) -> str:
    """Keep glyphs on fixed terminal cells; never stretch a growing text run."""
    namespace = 'http://www.w3.org/2000/svg'
    ET.register_namespace('', namespace)
    root = ET.fromstring(svg)
    width = root.attrib['viewBox'].split()[2]
    root.set('viewBox', f'0 0 {width} {height}')
    root.set('width', width)
    root.set('height', str(height))
    for rect in root.findall(f'{{{namespace}}}rect'):
        rect.set('height', str(height - 2))
    css = root.find(f'{{{namespace}}}style').text
    rules = {name: {key: value.strip() for key, value in re.findall(r'([\w-]+)\s*:\s*([^;]+)', body)}
             for name, body in re.findall(r'\.([\w-]+)\s*\{([^}]*)\}', css)}
    colors = {name: rule['fill'] for name, rule in rules.items() if 'fill' in rule}
    for group in root.iter(f'{{{namespace}}}g'):
        for element in list(group):
            if element.tag != f'{{{namespace}}}text' or 'textLength' not in element.attrib:
                continue
            text = element.text or ''
            x, y = float(element.attrib['x']), float(element.attrib['y'])
            positions = []
            for char in text:
                positions.append(str(x))
                x += 11 * cell_len(char)
            element.attrib.pop('textLength')
            if text and all(char in '▮▯▍' for char in text):
                color = colors[element.attrib['class']]
                for position, char in zip(positions, text, strict=True):
                    ET.SubElement(group, f'{{{namespace}}}rect', {
                        'x': str(float(position) + 2), 'y': str(y - 15),
                        'width': '3' if char == '▍' else '6', 'height': '16',
                        'fill': color if char != '▯' else 'none',
                        'stroke': color if char == '▯' else 'none', 'stroke-width': '1',
                    })
                group.remove(element)
                continue
            kept, places, lines = [], [], []
            for char, position in zip(text, positions, strict=True):
                arms = BOX_ARMS.get(char)
                if arms is None:
                    kept.append(char)
                    places.append(position)
                    continue
                # Box glyphs reach their cell edges, so rows join as in a terminal.
                left = float(position)
                cx, cy = left + 5.5, y - 6.3
                ends = (f'V{y - 18.5}', f'H{left + 11}', f'V{y + 5.9}', f'H{left}')
                lines += [f'M{cx} {cy}{end}' for arm, end in zip(arms, ends, strict=True) if arm]
            if lines:
                rule = rules[element.attrib['class']]
                ET.SubElement(group, f'{{{namespace}}}path', {
                    'd': ''.join(lines), 'fill': 'none', 'stroke': rule['fill'], 'stroke-width': '1.4',
                    'stroke-linecap': 'square', **({'opacity': rule['opacity']} if 'opacity' in rule else {}),
                })
            if kept:
                element.text = ''.join(kept)
                element.set('x', ' '.join(places))
            else:
                group.remove(element)
    return ET.tostring(root, encoding='unicode')


def assemble_gifs() -> None:
    from PIL import Image

    for manifest in sorted(FRAMES.glob('*/frames.json')):
        metadata = json.loads(manifest.read_text(encoding='utf-8'))
        frames = []
        for index in range(len(metadata['durations'])):
            with Image.open(manifest.parent / f'{index:03}.png') as source:
                frames.append(source.convert('RGB'))
        if len({frame.size for frame in frames}) != 1:
            raise ValueError(f'{manifest.parent.name}: animation frame dimensions differ')
        # One palette prevents tint changes between text and progress frames.
        swatches = Image.new('RGB', (frames[0].width, frames[0].height * 3))
        for offset, index in enumerate((0, len(frames) // 2, len(frames) - 1)):
            swatches.paste(frames[index], (0, offset * frames[0].height))
        palette = swatches.quantize(colors=128)
        indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
        indexed[0].save(OUTPUT / f'{manifest.parent.name}.gif', save_all=True,
                        append_images=indexed[1:], duration=metadata['durations'], loop=0,
                        optimize=True, disposal=1)
        print(f'{manifest.parent.name}: {len(frames)} frames')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble-gifs', action='store_true')
    if parser.parse_args().assemble_gifs:
        assemble_gifs()
        return
    sample = json.loads((OUTPUT / 'example.json').read_text(encoding='utf-8'))
    for appearance, background, foreground, cyan in (
        ('dark', (16, 23, 20), (238, 234, 226), (112, 207, 207)),
        ('light', (245, 243, 237), (22, 40, 31), (0, 101, 107)),
    ):
        palette = [foreground] * 8
        palette[2] = (40, 117, 69) if appearance == 'light' else (75, 151, 108)
        palette[6] = cyan
        theme = TerminalTheme(background, foreground, palette, palette)
        for suffix, columns in (('', 76), ('-mobile', 40)):
            for name in ('ingestion', 'status', 'scope'):
                with patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}):
                    frames = ([(render_scope(columns), 0)] if name == 'scope'
                              else render_frames(sample, name, columns))
                title = {'ingestion': 'Add documents', 'status': 'Selected status output',
                         'scope': 'What agents can search'}[name]
                measurement = Console(width=columns, height=1000, _environ={})
                rows = max(len(measurement.render_lines(Text.from_ansi(frame), pad=False))
                           for frame, _ in frames)
                artwork = [export_frame(frame, columns, rows, theme, title,
                                        dim_color='#59685e' if appearance == 'light' else None)
                           for frame, _ in frames]
                height = max(float(re.search(r'viewBox="0 0 [\d.]+ ([\d.]+)"', svg)[1]) for svg in artwork)
                artwork = [fixed_cells(svg, height) for svg in artwork]
                svg = artwork[-1]
                stem = f'{name}{suffix}-{appearance}'
                (OUTPUT / f'{stem}.svg').write_text(svg, encoding='utf-8')
                size = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
                width, height = size.groups()
                durations = [duration for _, duration in frames]
                if len(frames) > 1:
                    frame_dir = FRAMES / stem
                    frame_dir.mkdir(parents=True, exist_ok=True)
                    (frame_dir / 'frames.json').write_text(json.dumps({'durations': durations}), encoding='utf-8')
                html = ('<!doctype html><meta charset="utf-8"><style>'
                        f'html,body{{margin:0;background:rgb{background}}}svg{{display:block}}'
                        f'</style><div id="terminal" style="width:{width}px;height:{height}px"></div>'
                        '<script>const frames=' + json.dumps(artwork) + ';'
                        'const durations=' + json.dumps(durations) + ';'
                        'window.frameCount=frames.length;'
                        'window.showFrame=i=>document.getElementById("terminal").innerHTML=frames[i];'
                        'window.showFrame(frames.length-1);'
                        'window.play=()=>{let i=0;function next(){window.showFrame(i);'
                        'let delay=durations[i];i=(i+1)%frames.length;setTimeout(next,delay)}next()};'
                        'if(location.search.includes("play"))window.play();</script>')
                (OUTPUT / f'{stem}.html').write_text(html, encoding='utf-8')
                print(f'{stem}: {width} x {height}')


if __name__ == '__main__':
    main()
