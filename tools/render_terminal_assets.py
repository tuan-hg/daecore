"""Draw the documentation's terminal pictures in light and dark SVG, or verify them with --check.

Run with the development Python and PYTHONPATH=src. It draws example data through the commands' own screen code and
opens no store. The `add` animation also gets an HTML page, whose frames are captured at device scale 2.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from rich.cells import cell_len
from rich.console import Console
from rich.terminal_theme import TerminalTheme
from rich.text import Text

from daecore import term
from daecore.term.events import ProgressEvent
from daecore.term.live_row import LiveRow, Silent
from daecore.term.loader import FRAME_SECONDS
from daecore.term.loader import frame as loader_frame
from daecore.term.running import Canvas, Running

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.terminal_screens import STILLS  # noqa: E402

OUTPUT = ROOT / 'assets' / 'terminal'
FRAMES = ROOT / 'dist' / 'terminal-frames'
# Arms each box-drawing glyph extends to its cell edges: up, right, down, left.
BOX_ARMS = {
    '─': (0, 1, 0, 1), '│': (1, 0, 1, 0), '┌': (0, 1, 1, 0), '┐': (0, 0, 1, 1),
    '└': (1, 1, 0, 0), '┘': (1, 0, 0, 1), '├': (1, 1, 1, 0), '┤': (1, 0, 1, 1),
    '┬': (0, 1, 1, 1), '┴': (1, 1, 0, 1),
}
# The bits of a Braille glyph, whose first is U+2800: its rows from the top, each with the left dot and the right one.
BRAILLE = range(0x2800, 0x2900)
BRAILLE_DOTS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))


class Terminal(io.StringIO):
    encoding = 'utf-8'

    def isatty(self):
        return True


class Recording:
    """The frames of one illustrated command: its typing, then its screen as it changes."""

    def __init__(self, command: str, columns: int) -> None:
        self.stream, self.columns = Terminal(), columns
        self.column = 0  # where the bars start
        sign = term.style('$ ', 'dim', stream=self.stream)
        self.prompt = sign + command + '\n\n'
        self.frames = [(sign + command[:index] + '▍', 60 if index else 500) for index in range(len(command) + 1)]

    def screen(self) -> str:
        return self.prompt + self.stream.getvalue()

    def add(self, frame: str, milliseconds: int) -> None:
        self.frames.append((frame, milliseconds))

    def run(self, events, milliseconds: int) -> None:
        """The live row, one event a frame, beneath what the command has printed so far."""
        above = self.screen()
        for index, event in enumerate(events):
            running = Running(event)
            if event.total is not None:
                self.column = max(self.column, running.column)
            mark = term.style(loader_frame(index * FRAME_SECONDS, self.stream), 'bold', stream=self.stream)
            self.add(above + running.rows(Canvas(self.stream, self.columns - 2, mark, self.column)), milliseconds)

    def answer(self) -> str:
        """Hold on the question, then answer it."""
        asked = self.screen()
        self.add(asked + '▍', 1100)
        self.add(asked + 'y', 400)
        self.stream.write('y\n')
        return 'y'


FOLDERS = ('docs/', 'docs/decisions/', 'docs/runbooks/', 'guides/', 'notes/')
PLACES = ('docs/overview.md', 'docs/previews.md', 'docs/architecture.md', 'docs/deploy.md', 'docs/runbooks/restore.md',
          'docs/guide.pdf', 'docs/decisions/0002-storage.md')
HEADING = ('cedar', None)


def found(files: int, steps: int):
    return (ProgressEvent('Finding files', round(files * (index + 1) / steps), tally='found',
                          place=FOLDERS[index % len(FOLDERS)], heading=HEADING) for index in range(steps))


def measured(label: str, files: int, steps: int):
    return (ProgressEvent(label, round(files * index / (steps - 1)), files, place=PLACES[index % len(PLACES)],
                          heading=HEADING) for index in range(steps))


def record_ingestion(sample: dict, columns: int) -> list[tuple[str, int]]:
    """A condensed first ``add``. Its flow, review, question and verdict are the add command's own screen; only the
    plan is typed here, with the recorded counts."""
    from types import SimpleNamespace

    from daecore.cli.commands import add as command

    recording = Recording('daecore add "C:/projects/cedar"', columns)
    stream, files, passages = recording.stream, sample['files'], sample['passages']
    root = r'C:\projects\cedar'
    plan = SimpleNamespace(entry=SimpleNamespace(display_name='cedar', workspace_id='ws-cedar', git_remote=None),
                           registry=SimpleNamespace(workspaces=()), is_update=False, document_count=files)
    report = {'groups': [], 'copies_only': 0, 'unexamined': 0, 'not_fully_compared': []}
    # The recording draws the live row itself, so the flow keeps only its rows, its receipts and their wrapping.
    row = LiveRow(stream, display=Silent())
    # A historical rebuild is not a first-add benchmark. Keep timing
    # out of this illustration rather than inventing a faster result.
    with (patch('daecore.term.lifecycle.fmt_secs', return_value=''), patch('daecore.term.running.fmt_clock', return_value=''),
          command._flow(SimpleNamespace(), root, False, stream) as flow):
        for kind, label in (('preflight', 'Reading the folder'), ('resolved', 'Checking its files')):
            flow.stage(kind, label, detail=root)
            recording.run([ProgressEvent(label, note=root)] * 4, 180)
        command._render_plan(plan, {'agent_memory': command._agent_memory_note()}, stream, report)
        command._ask(plan, report, flow, stream, assume_yes=False, input_fn=recording.answer)
        flow.stage('apply', 'Adding the workspace', detail='cedar', settled='Workspace added')
        flow.stage('verify', 'Indexing its files', detail='cedar')
        recording.run(found(files, 6), 160)
        recording.run(measured('Looking for changes', files, 7), 150)
        recording.run(measured('Indexing files', files, 13), 150)
        term.step('ok', 'cedar', detail=f"{term.count(files, 'file')} indexed", persistent=True, stream=stream)
        flow.finish('ready', detail=f"{term.count(passages, 'passage')} in workspace 'cedar'")
    row.close()
    recording.add(recording.screen().rstrip(), 3500)
    return recording.frames


@dataclass(frozen=True)
class Look:
    """One appearance of the pictures. ``dim`` replaces the terminal's own dim on a light ground."""

    name: str
    background: tuple[int, int, int]
    foreground: tuple[int, int, int]
    cyan: tuple[int, int, int]
    green: tuple[int, int, int]
    yellow: tuple[int, int, int]
    red: tuple[int, int, int]
    border: str
    dim: str | None = None

    @property
    def theme(self) -> TerminalTheme:
        palette = [self.foreground] * 8
        palette[1], palette[2], palette[3], palette[6] = self.red, self.green, self.yellow, self.cyan
        return TerminalTheme(self.background, self.foreground, palette, palette)


LOOKS = (
    Look('dark', (16, 23, 20), (238, 234, 226), (112, 207, 207), (75, 151, 108), (224, 176, 72), (240, 120, 110),
         '#2a3b33'),
    Look('light', (245, 243, 237), (22, 40, 31), (0, 101, 107), (40, 117, 69), (138, 97, 0), (176, 42, 36), '#d5d0c3', dim='#59685e'),
)


def export_frame(frame: str, columns: int, rows: int, look: Look) -> str:
    console = Console(file=io.StringIO(), record=True, width=columns, height=1000,
                      force_terminal=True, color_system='truecolor', legacy_windows=False, _environ={})
    text = Text.from_ansi(frame)
    dimmed = [span for span in text.spans if console.get_style(span.style).dim] if look.dim else []
    for span in dimmed:
        text.stylize(f'not dim {look.dim}', span.start, span.end)
    rendered_rows = len(console.render_lines(text, pad=False))
    console.print(text)
    console.print('\n' * max(0, rows - rendered_rows), end='')
    svg = console.export_svg(title='', theme=look.theme, clear=False, font_aspect_ratio=0.55)
    svg = re.sub(r'@font-face\s*\{.*?\}', '', svg, flags=re.S)
    svg = svg.replace('Fira Code, monospace', 'Consolas, "Liberation Mono", monospace')
    return re.sub(r'<circle[^>]*/>', '', svg)


SVG = 'http://www.w3.org/2000/svg'
CELL = 11
# The room Rich leaves at the top for a window title, which these pictures do not have.
_TITLE_BAR = 26


class Glyphs:
    """The text of one picture on fixed terminal cells: a growing text run is never stretched."""

    def __init__(self, css: str) -> None:
        self._rules = {name: {key: value.strip() for key, value in re.findall(r'([\w-]+)\s*:\s*([^;]+)', body)}
                       for name, body in re.findall(r'\.([\w-]+)\s*\{([^}]*)\}', css)}

    def place(self, group, element) -> None:
        text, x = element.text or '', float(element.attrib['x'])
        cells = []
        for char in text:
            cells.append((char, x))
            x += CELL * cell_len(char)
        element.attrib.pop('textLength')
        if text and all(char in '▮▯▍' for char in text):
            self._draw_bar(group, element, cells)
            group.remove(element)
            return
        self._draw_boxes(group, element, [cell for cell in cells if cell[0] in BOX_ARMS])
        self._draw_braille(group, element, [cell for cell in cells if ord(cell[0]) in BRAILLE])
        letters = [cell for cell in cells if cell[0] not in BOX_ARMS and ord(cell[0]) not in BRAILLE]
        if letters:
            element.text = ''.join(char for char, _x in letters)
            element.set('x', ' '.join(str(x) for _char, x in letters))
        else:
            group.remove(element)

    def _draw_bar(self, group, element, cells) -> None:
        color, y = self._rules[element.attrib['class']]['fill'], float(element.attrib['y'])
        for char, x in cells:
            ET.SubElement(group, f'{{{SVG}}}rect', {
                'x': str(x + 2), 'y': str(y - 15),
                'width': '3' if char == '▍' else '6', 'height': '16',
                'fill': color if char != '▯' else 'none',
                'stroke': color if char == '▯' else 'none', 'stroke-width': '1',
            })

    def _draw_boxes(self, group, element, cells) -> None:
        """Box glyphs reach their cell edges, so rows join as in a terminal."""
        if not cells:
            return
        y, lines = float(element.attrib['y']), []
        for char, left in cells:
            centre = f'M{left + 5.5} {y - 6.3}'
            ends = (f'V{y - 18.5}', f'H{left + CELL}', f'V{y + 5.9}', f'H{left}')
            lines += [centre + end for arm, end in zip(BOX_ARMS[char], ends, strict=True) if arm]
        rule = self._rules[element.attrib['class']]
        ET.SubElement(group, f'{{{SVG}}}path', {
            'd': ''.join(lines), 'fill': 'none', 'stroke': rule['fill'], 'stroke-width': '1.4',
            'stroke-linecap': 'square', **({'opacity': rule['opacity']} if 'opacity' in rule else {}),
        })

    def _draw_braille(self, group, element, cells) -> None:
        """The logo's dots, which not every reader's fonts have. The gap between two rows of text stays open, as in a
        terminal."""
        y = float(element.attrib['y'])
        dots = [(x + 2.75 + 5.5 * side, y - 14 + 5.4 * row) for char, x in cells
                for row, bits in enumerate(BRAILLE_DOTS) for side, bit in enumerate(bits) if ord(char) & bit]
        if dots:
            ET.SubElement(group, f'{{{SVG}}}path', {
                'd': ''.join(f'M{x:g} {y:g}h0' for x, y in dots), 'fill': 'none',
                'stroke': self._rules[element.attrib['class']]['fill'], 'stroke-width': '4.6', 'stroke-linecap': 'round',
            })


def fixed_cells(svg: str, height: float, *, border_color: str) -> str:
    """Give a picture its height and border, and put its glyphs on fixed cells."""
    ET.register_namespace('', SVG)
    root = ET.fromstring(svg)
    width = root.attrib['viewBox'].split()[2]
    height -= _TITLE_BAR
    root.set('viewBox', f'0 {_TITLE_BAR} {width} {height}')
    root.set('width', width)
    root.set('height', str(height))
    for rect in root.findall(f'{{{SVG}}}rect'):
        rect.set('y', str(_TITLE_BAR + 1))
        rect.set('height', str(height - 2))
        rect.set('stroke', border_color)
        rect.set('stroke-width', '1')
    glyphs = Glyphs(root.find(f'{{{SVG}}}style').text)
    for group in root.iter(f'{{{SVG}}}g'):
        for element in [child for child in group if child.tag == f'{{{SVG}}}text' and 'textLength' in child.attrib]:
            glyphs.place(group, element)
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


def player(artwork: list[str], durations: list[int], look: Look, width: str, height: str) -> str:
    """A page that shows the frames, for the capture script and a preview."""
    return ('<!doctype html><meta charset="utf-8"><style>'
            f'html,body{{margin:0;background:rgb{look.background}}}svg{{display:block}}'
            f'</style><div id="terminal" style="width:{width}px;height:{height}px"></div>'
            '<script>const frames=' + json.dumps(artwork) + ';'
            'const durations=' + json.dumps(durations) + ';'
            'window.frameCount=frames.length;'
            'window.showFrame=i=>document.getElementById("terminal").innerHTML=frames[i];'
            'window.showFrame(frames.length-1);'
            'window.play=()=>{let i=0;function next(){window.showFrame(i);'
            'let delay=durations[i];i=(i+1)%frames.length;setTimeout(next,delay)}next()};'
            'if(location.search.includes("play"))window.play();</script>')


def pictures(look: Look, suffix: str, columns: int):
    """Each picture's file name and frames. A still has one frame."""
    with patch.dict(os.environ, {'COLUMNS': str(columns), 'FORCE_COLOR': '1', 'NO_COLOR': ''}):
        sample = json.loads((OUTPUT / 'example.json').read_text(encoding='utf-8'))
        yield f'ingestion{suffix}-{look.name}', record_ingestion(sample['ingestion'], columns)
        for still in STILLS:
            yield f'{still.key}{suffix}-{look.name}', [(still.text(columns, Terminal()), 0)]


def draw(frames: list[tuple[str, int]], columns: int, look: Look) -> list[str]:
    measurement = Console(width=columns, height=1000, _environ={})
    rows = max(len(measurement.render_lines(Text.from_ansi(frame), pad=False)) for frame, _ in frames)
    artwork = [export_frame(frame, columns, rows, look) for frame, _ in frames]
    tallest = max(float(re.search(r'viewBox="0 0 [\d.]+ ([\d.]+)"', svg)[1]) for svg in artwork)
    return [fixed_cells(svg, tallest, border_color=look.border) for svg in artwork]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble-gifs', action='store_true')
    parser.add_argument('--check', action='store_true', help='fail if a picture is missing, stale or unexpected')
    args = parser.parse_args(argv)
    if args.assemble_gifs:
        assemble_gifs()
        return 0
    drawn = {}
    for look in LOOKS:
        for suffix, columns in (('', 76), ('-mobile', 44)):
            for stem, frames in pictures(look, suffix, columns):
                # A row that fills the drawing's whole width would wrap in it, so it gets one more column.
                artwork = draw(frames, columns + 1, look)
                drawn[OUTPUT / f'{stem}.svg'] = artwork[-1].encode('utf-8')
                if len(frames) > 1 and not args.check:
                    write_player(stem, artwork, [duration for _, duration in frames], look)
    if args.check:
        stale = [path.name for path, data in drawn.items() if not path.is_file() or path.read_bytes() != data]
        extra = [path.name for path in OUTPUT.glob('*.svg') if path not in drawn]
        for name in stale + extra:
            print(f'out of date: assets/terminal/{name}', file=sys.stderr)
        return 1 if stale or extra else 0
    for path, data in drawn.items():
        path.write_bytes(data)
    print(f'wrote {len(drawn)} pictures to {OUTPUT.relative_to(ROOT).as_posix()}')
    return 0


def write_player(stem: str, artwork: list[str], durations: list[int], look: Look) -> None:
    """The page from which the animation's frames are captured."""
    width, height = re.search(r'viewBox="[\d.]+ [\d.]+ ([\d.]+) ([\d.]+)"', artwork[-1]).groups()
    (FRAMES / stem).mkdir(parents=True, exist_ok=True)
    (FRAMES / stem / 'frames.json').write_text(json.dumps({'durations': durations}), encoding='utf-8')
    (OUTPUT / f'{stem}.html').write_text(player(artwork, durations, look, width, height), encoding='utf-8')


if __name__ == '__main__':
    raise SystemExit(main())
