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
from daecore.term.loader import FRAME_SECONDS, LABEL_COLUMN
from daecore.term.loader import frame as loader_frame
from daecore.term.loader import lead as loader_lead
from daecore.term.loader import working as loader_working
from daecore.term.progress import _bar_row, _count_row
from daecore.term.rendering import _with_reason, _wrap_row

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'assets' / 'terminal'
FRAMES = ROOT / 'dist' / 'terminal-frames'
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
    frames = [(term.style('$ ', 'dim', stream=stream) + command[:index] + '▍',
               500 if index == 0 else 60) for index in range(len(command) + 1)]
    prompt = term.style('$ ', 'dim', stream=stream) + command + '\n\n'
    with patch.dict(os.environ, {'COLUMNS': str(columns), 'FORCE_COLOR': '1', 'NO_COLOR': ''}):
        if name == 'ingestion':
            row = sample['ingestion']
            files = row['files']
            passages = row['passages']
            # A historical rebuild is not a first-add benchmark. Keep timing
            # out of this illustration rather than inventing a faster result.
            with patch('daecore.term.lifecycle.fmt_secs', return_value=''):
                flow = term.lifecycle(r'Adding C:\projects\cedar', stream=stream)
                # Freeze animation only; the actual flow owns receipts and wrapping.
                flow._live = False
                with flow:
                    flow.stage('preflight', 'Resolving workspace intake', detail=r'C:\projects\cedar')
                    prefix = prompt + stream.getvalue()
                    margin = ' ' * LABEL_COLUMN
                    body = _with_reason(loader_working('Resolving workspace intake'), r'C:\projects\cedar', stream)
                    for index in range(8):
                        mark = term.style(loader_frame(index * FRAME_SECONDS, stream), 'bold', stream=stream)
                        loading = _wrap_row(body, columns - 2, prefix=loader_lead(stream) + mark + ' ', hang=margin)
                        frames.append((prefix + loading, 180))
                    # The real add command resolves its files before the plan
                    # and approval. Keep the reviewed document count visible.
                    term.panel('Workspace', [
                        ('workspace', 'cedar'),
                        ('root', r'C:\projects\cedar'),
                        ('provenance', 'no git provenance'),
                        ('sources', '1'),
                        ('documents', f'{files:,}'),
                        ('agent memory',
                         'Claude Code memory for this folder connects at the next sync, '
                         'unless you disconnected it or left it unticked in setup'),
                    ], stream=stream)
                    question = "Register 'cedar' and build its corpus? [y/N] "
                    frames.append((prompt + stream.getvalue() + question + '▍', 1100))
                    frames.append((prompt + stream.getvalue() + question + 'y', 400))
                    stream.write(question + 'y\n')
                    flow.stage('approval', 'Approval', detail='interactive confirmation')
                    flow.approval_granted(detail='interactive approval granted')
                    flow.stage('apply', 'Adding workspace', detail='cedar', settled='Workspace registered')
                    flow.stage('verify', 'Indexing workspace files', detail='cedar')
                    prefix = prompt + stream.getvalue()
                    sample_folders = ('docs/', 'docs/decisions/', 'docs/runbooks/', 'guides/', 'notes/')
                    for index in range(6):
                        ratio = (index + 1) / 6
                        mark = term.style(loader_frame(index * FRAME_SECONDS, stream), 'bold', stream=stream)
                        frame = _count_row(
                            'Finding files', round(files * ratio), 'found',
                            width=columns - 2, mark=mark,
                            place=sample_folders[index % len(sample_folders)],
                            heading=('cedar', None), stream=stream,
                        )
                        frames.append((prefix + frame, 160))
                    sample_places = (
                        'docs/overview.md', 'docs/previews.md', 'docs/architecture.md',
                        'docs/deploy.md', 'docs/runbooks/restore.md', 'docs/guide.pdf',
                        'docs/decisions/0002-storage.md',
                    )
                    for label, steps in (
                        ('Looking for changes', 7),
                        ('Indexing files', 13),
                    ):
                        for index in range(steps):
                            ratio = index / (steps - 1)
                            place = sample_places[index % len(sample_places)]
                            frame = _bar_row(label, round(files * ratio), files,
                                             width=columns - 2, cells=24,
                                             place=place, heading=('cedar', None),
                                             stream=stream)
                            frames.append((prefix + frame, 150))
                    term.step('ok', 'cedar', detail=f'{files:,} files indexed',
                              persistent=True, stream=stream)
                    term.step('info', 'Ingestion evidence', detail='daecore sources --workspace cedar',
                              stream=stream)
                    flow.finish('ready', title='Workspace ready',
                                detail=f"{passages:,} passages in workspace 'cedar'")
            frames.append((prompt + stream.getvalue().rstrip(), 3500))
        else:
            frames.append((prompt.rstrip(), 180))
            for block in sample['status_panels']:
                term.panel(block['title'], block['rows'], stream=stream)
                frames.append((prompt + stream.getvalue().lstrip('\n').rstrip(), 450))
            frames[-1] = (frames[-1][0], 4500)
    return frames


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


def fixed_cells(svg: str, height: float, *, border_color: str) -> str:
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
        rect.set('stroke', border_color)
        rect.set('stroke-width', '1')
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
            for name in ('ingestion', 'status'):
                with patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}):
                    frames = render_frames(sample, name, columns)
                title = {'ingestion': 'Add documents', 'status': 'Selected status output'}[name]
                measurement = Console(width=columns, height=1000, _environ={})
                rows = max(len(measurement.render_lines(Text.from_ansi(frame), pad=False))
                           for frame, _ in frames)
                artwork = [export_frame(frame, columns, rows, theme, title,
                                        dim_color='#59685e' if appearance == 'light' else None)
                           for frame, _ in frames]
                height = max(float(re.search(r'viewBox="0 0 [\d.]+ ([\d.]+)"', svg)[1]) for svg in artwork)
                border = '#2a3b33' if appearance == 'dark' else '#d5d0c3'
                artwork = [fixed_cells(svg, height, border_color=border) for svg in artwork]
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
