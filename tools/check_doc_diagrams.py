"""Check the documentation diagrams as a browser draws them, and optionally write previews.

GitHub shows each diagram as an image in the reader's system font, so every label is measured in several fonts:
it keeps at least 6 pixels each side in Segoe UI (Windows) and Arial (the width of Linux's Liberation Sans),
and does not overflow in Verdana, a wide font that stands in for wider fallbacks. The check also reports labels
that overlap, arrows that cross a box or a label, arrows that cross each other, and arrows whose lines join in a
way that suggests a link the diagram does not draw. Needs Microsoft Edge or Google Chrome:

    python tools/check_doc_diagrams.py                 # report problems; exit 1 if any
    python tools/check_doc_diagrams.py --preview DIR   # also write DIR/KEY.png, light above dark at 880 pixels
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIAGRAMS = ROOT / 'assets' / 'diagrams'
FONTS = {'Segoe UI': 6, 'Arial': 6, 'Verdana': 0}  # font: the least room each side of a box label, in pixels
BROWSERS = (
    r'%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe',
    r'%ProgramFiles%\Microsoft\Edge\Application\msedge.exe',
    r'%ProgramFiles%\Google\Chrome\Application\chrome.exe',
    r'%LocalAppData%\Google\Chrome\Application\chrome.exe',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
    'google-chrome', 'chromium', 'chromium-browser', 'microsoft-edge',
)

MEASURE = r'''
const report = {missing: [], problems: []};
const probe = font => {
  const c = document.createElement('canvas').getContext('2d');
  c.font = `20px '${font}', monospace`; const a = c.measureText('Mwli0 extraction').width;
  c.font = '20px monospace'; return Math.abs(a - c.measureText('Mwli0 extraction').width) > 0.5;
};
const overlaps = (a, b, m = 0.5) => a.x < b.x + b.w - m && b.x < a.x + a.w - m && a.y < b.y + b.h - m && b.y < a.y + a.h - m;
const inside = (x, y, r, t = 0) => x >= r.x - t && x <= r.x + r.w + t && y >= r.y - t && y <= r.y + r.h + t;
const segments = d => {
  let x = 0, y = 0; const out = [];
  for (const step of d.match(/[MHV]-?[\d.]+(?:\s-?[\d.]+)?/g)) {
    const v = step.slice(1).trim().split(/\s+/).map(Number);
    if (step[0] === 'M') [x, y] = v;
    else if (step[0] === 'H') { out.push({x1: x, y1: y, x2: v[0], y2: y}); x = v[0]; }
    else { out.push({x1: x, y1: y, x2: x, y2: v[0]}); y = v[0]; }
  }
  return out;
};
const span = g => ({x: Math.min(g.x1, g.x2), y: Math.min(g.y1, g.y2), w: Math.abs(g.x2 - g.x1), h: Math.abs(g.y2 - g.y1)});
const hits = (g, r, m) => { const s = span(g); return s.x < r.x + r.w - m && s.x + s.w > r.x + m && s.y < r.y + r.h - m && s.y + s.h > r.y + m; };

function check(svg, key, font, room) {
  const problem = text => report.problems.push(`${key} (${font}): ${text}`);
  const rects = [...svg.querySelectorAll('rect')].map(r => ({
    x: +r.getAttribute('x'), y: +r.getAttribute('y'), w: +r.getAttribute('width'), h: +r.getAttribute('height'),
    rx: +r.getAttribute('rx'), frame: r.getAttribute('fill') === 'none'}));
  const boxes = rects.filter(r => !r.frame), frames = rects.filter(r => r.frame);
  const texts = [...svg.querySelectorAll('text')].map(t => {
    const b = t.getBBox();
    return {s: t.textContent, x: +t.getAttribute('x'), y: +t.getAttribute('y'), b: {x: b.x, y: b.y, w: b.width, h: b.height},
            kind: t.getAttribute('letter-spacing') ? 'group label' : t.getAttribute('font-style') ? 'arrow label' : 'box'};
  });
  const title = r => r ? (texts.find(t => t.kind === 'box' && inside(t.x, t.y, r)) || {s: `box at ${r.x}, ${r.y}`}).s : 'no box';
  const view = svg.viewBox.baseVal;
  for (const t of texts) {
    if (t.b.x < view.x || t.b.x + t.b.w > view.x + view.width || t.b.y < view.y || t.b.y + t.b.h > view.y + view.height)
      problem(`"${t.s}" runs outside the picture`);
    if (t.kind === 'box') {
      const r = boxes.find(r => inside(t.x, t.y, r));
      let inset = 0;
      if (r.rx * 2 >= r.h - 0.5) {  // a rounded end loses width away from the box's middle
        const radius = r.h / 2, middle = r.y + radius;
        for (const edge of [t.b.y, t.b.y + t.b.h]) {
          const d = Math.min(Math.abs(edge - middle), radius);
          inset = Math.max(inset, radius - Math.sqrt(radius * radius - d * d));
        }
      }
      const spare = Math.min(t.b.x - r.x - inset, r.x + r.w - inset - t.b.x - t.b.w);
      if (spare < room) problem(`"${t.s}" has ${spare.toFixed(1)} px each side in "${title(r)}", needs ${room}`);
    } else {
      for (const r of boxes) if (overlaps(t.b, r)) problem(`${t.kind} "${t.s}" overlaps "${title(r)}"`);
      const frame = t.kind === 'group label' && frames.find(f => inside(t.x, t.y, f));
      if (frame && t.b.x + t.b.w > frame.x + frame.w - 6) problem(`group label "${t.s}" is wider than its group`);
    }
  }
  for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++)
    if (overlaps(texts[i].b, texts[j].b)) problem(`"${texts[i].s}" overlaps "${texts[j].s}"`);
  for (const f of frames) for (const r of boxes)
    if (overlaps(f, r) && !(r.x >= f.x && r.x + r.w <= f.x + f.w && r.y >= f.y && r.y + r.h <= f.y + f.h))
      problem(`a group frame cuts through "${title(r)}"`);

  const endBox = (x, y, t) => boxes.find(r => inside(x, y, r, t) && !inside(x, y, {x: r.x + t, y: r.y + t, w: r.w - 2 * t, h: r.h - 2 * t}));
  const arrows = [...svg.querySelectorAll('path[marker-end]')].map(p => {
    const ss = segments(p.getAttribute('d')), first = ss[0], last = ss[ss.length - 1];
    return {ss, from: endBox(first.x1, first.y1, 2), to: endBox(last.x2, last.y2, 3)};
  });
  const name = a => `${title(a.from)} → ${title(a.to)}`;
  for (const a of arrows) {
    for (const r of boxes) if (r !== a.from && r !== a.to && a.ss.some(g => hits(g, r, 2))) problem(`arrow ${name(a)} crosses "${title(r)}"`);
    for (const t of texts) if (t.kind !== 'box' && a.ss.some(g => hits(g, {x: t.b.x - 1, y: t.b.y - 1, w: t.b.w + 2, h: t.b.h + 2}, 0)))
      problem(`arrow ${name(a)} crosses the ${t.kind} "${t.s}"`);
  }
  // Arrows whose lines touch form one network. It reads clearly only when every start in it links to every end.
  const on = (x, y, g) => x >= Math.min(g.x1, g.x2) - 0.5 && x <= Math.max(g.x1, g.x2) + 0.5 && y >= Math.min(g.y1, g.y2) - 0.5 && y <= Math.max(g.y1, g.y2) + 0.5;
  const parent = arrows.map((_, i) => i), root = i => parent[i] === i ? i : (parent[i] = root(parent[i]));
  for (let i = 0; i < arrows.length; i++) for (let j = i + 1; j < arrows.length; j++) {
    let joined = false, crossed = false;
    for (const a of arrows[i].ss) for (const b of arrows[j].ss) {
      const av = a.x1 === a.x2, bv = b.x1 === b.x2;
      if (av === bv) {
        const same = av ? Math.abs(a.x1 - b.x1) < 0.5 : Math.abs(a.y1 - b.y1) < 0.5;
        const sa = span(a), sb = span(b);
        const shared = av ? Math.min(sa.y + sa.h, sb.y + sb.h) - Math.max(sa.y, sb.y) : Math.min(sa.x + sa.w, sb.x + sb.w) - Math.max(sa.x, sb.x);
        if (same && shared > -0.5) joined = true;
      } else {
        const v = av ? a : b, h = av ? b : a;
        if (on(v.x1, h.y1, v) && on(v.x1, h.y1, h)) {
          const atEnd = [v.y1, v.y2].some(y => Math.abs(y - h.y1) < 0.5) || [h.x1, h.x2].some(x => Math.abs(x - v.x1) < 0.5);
          if (atEnd) joined = true; else crossed = true;
        }
      }
    }
    if (joined) parent[root(i)] = root(j);
    else if (crossed) problem(`arrows ${name(arrows[i])} and ${name(arrows[j])} cross`);
  }
  const drawn = new Set(arrows.map(a => `${boxes.indexOf(a.from)}>${boxes.indexOf(a.to)}`));
  const networks = new Map();
  arrows.forEach((a, i) => networks.set(root(i), [...(networks.get(root(i)) || []), a]));
  for (const net of networks.values()) for (const from of new Set(net.map(a => a.from))) for (const to of new Set(net.map(a => a.to)))
    if (!drawn.has(`${boxes.indexOf(from)}>${boxes.indexOf(to)}`)) problem(`joined lines suggest an arrow ${title(from)} → ${title(to)}`);
}

for (const [font, room] of Object.entries(FONTS)) {
  if (!probe(font)) { report.missing.push(font); continue; }
  for (const div of document.querySelectorAll('div[data-key]')) {
    const svg = div.querySelector('svg');
    svg.setAttribute('font-family', `'${font}'`);
    check(svg, div.dataset.key, font, room);
  }
}
document.getElementById('report').textContent = JSON.stringify(report);
'''


def browser(explicit: str | None) -> str:
    for candidate in ([explicit] if explicit else BROWSERS):
        path = os.path.expandvars(candidate)
        if Path(path).is_file():
            return path
        if found := shutil.which(path):
            return found
    raise SystemExit('No Edge or Chrome found; pass --browser PATH.')


def keys() -> list[str]:
    return sorted(path.name.removesuffix('-light.svg') for path in DIAGRAMS.glob('*-light.svg'))


def measure(exe: str, work: Path) -> dict:
    blocks = ''.join(f'<div data-key="{key}">{(DIAGRAMS / f"{key}-light.svg").read_text(encoding="utf-8")}</div>'
                     for key in keys())
    page = work / 'measure.html'
    page.write_text('<!doctype html><meta charset="utf-8"><body>' + blocks + '<pre id="report"></pre>'
                    f'<script>const FONTS = {json.dumps(FONTS)};{MEASURE}</script>', encoding='utf-8')
    dom = subprocess.run([exe, '--headless', '--disable-gpu', '--virtual-time-budget=5000', '--dump-dom', page.as_uri()],
                         capture_output=True, timeout=180).stdout.decode('utf-8', 'replace')
    found = re.search(r'<pre id="report">(.*?)</pre>', dom, re.S)
    if found is None or not found[1]:
        raise SystemExit('The browser returned no measurements.')
    unescaped = found[1].replace('&quot;', '"').replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')
    return json.loads(unescaped)


def preview(exe: str, work: Path, out: Path) -> None:
    """Write each diagram as GitHub shows it in an 880-pixel column: light on white above dark on GitHub's dark."""
    out.mkdir(parents=True, exist_ok=True)
    for key in keys():
        light, dark = ((DIAGRAMS / f'{key}-{theme}.svg').read_text(encoding='utf-8') for theme in ('light', 'dark'))
        page = work / f'{key}.html'
        page.write_text('<!doctype html><meta charset="utf-8"><style>body{margin:0}div{width:880px;padding:16px}'
                        'svg{max-width:100%;height:auto}</style>'
                        f'<div style="background:#ffffff">{light}</div><div style="background:#0d1117">{dark}</div>',
                        encoding='utf-8')
        subprocess.run([exe, '--headless', '--disable-gpu', '--hide-scrollbars', f'--screenshot={out / f"{key}.png"}',
                        '--window-size=912,1100', page.as_uri()], check=True, capture_output=True, timeout=60)
        print(f'wrote {out / f"{key}.png"}')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--preview', type=Path, metavar='DIR', help='also write a PNG of each diagram to DIR')
    parser.add_argument('--browser', help='the Edge or Chrome program to use')
    args = parser.parse_args(argv)
    exe = browser(args.browser)
    with tempfile.TemporaryDirectory() as work:
        report = measure(exe, Path(work))
        if args.preview:
            preview(exe, Path(work), args.preview)
    for font in report['missing']:
        print(f'not checked in {font}: the font is not installed', file=sys.stderr)
    problems = list(dict.fromkeys(report['problems']))
    for problem in problems:
        print(problem, file=sys.stderr)
    checked = [font for font in FONTS if font not in report['missing']]
    print(f'{len(keys())} diagrams checked in {", ".join(checked) or "no font"}: {len(problems)} problems')
    return 1 if problems or not checked else 0


if __name__ == '__main__':
    raise SystemExit(main())
