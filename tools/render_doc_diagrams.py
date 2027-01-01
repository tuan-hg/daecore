"""Render the documentation diagrams in light and dark SVG, or verify them with --check."""
import argparse
import ast
import html
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'assets' / 'diagrams'


def constant(module: str, name: str) -> float:
    """Read a numeric limit, or a delay in hours, from source without importing the product."""
    text = (ROOT / 'src' / 'daecore' / module).read_text(encoding='utf-8')
    match = re.search(rf'^{name}\s*=\s*(?:timedelta\(hours=)?([0-9.]+)\)?\s*$', text, re.MULTILINE)
    if match is None:
        raise LookupError(f'{name} is not a plain number in src/daecore/{module}')
    return float(match[1])


def literal(module: str, name: str):
    """A module-level literal on one line, such as a tuple of limits, read the same way as `constant`."""
    text = (ROOT / 'src' / 'daecore' / module).read_text(encoding='utf-8')
    match = re.search(rf'^{name}\s*=\s*(.+)$', text, re.MULTILINE)
    if match is None:
        raise LookupError(f'{name} is not a one-line literal in src/daecore/{module}')
    return ast.literal_eval(match[1])


THEMES = {
    'light': dict(text='#16281F', muted='#59685E', line='#7A867E', box='#F5F3ED', box_line='#B9C0B9',
                  accent='#00656B', accent_box='#E3EFEE', end_box='#16281F', end_text='#EEEAE2',
                  quiet_box='#FBFAF6', group='#D9D6CE', group_text='#59685E'),
    'dark': dict(text='#EEEAE2', muted='#9AA39E', line='#7F8B84', box='#18211D', box_line='#3A4640',
                 accent='#70CFCF', accent_box='#13292A', end_box='#EEEAE2', end_text='#101714',
                 quiet_box='#121915', group='#2C3530', group_text='#9AA39E'),
}
FONT = "'Segoe UI', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"
MONO = "'Cascadia Mono', Consolas, 'SFMono-Regular', Menlo, monospace"
GAP, WIDTH, ROW = 22, 126, 64


@dataclass
class Diagram:
    """One diagram: where it goes, its alt text, and its boxes, arrows and groups."""

    key: str
    page: str
    alt: str
    nodes: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)
    groups: list = field(default_factory=list)
    box: int = WIDTH

    def node(self, name, col, row, lines, kind='step'):
        """Keep boxes on each row equally tall so their connecting arrows stay level."""
        y = 28 + row * ROW
        self.nodes[name] = dict(x=24 + col * (self.box + GAP), y=y, w=self.box, lines=lines, kind=kind)
        neighbours = [n for n in self.nodes.values() if n['y'] == y]
        tallest = max(22 + 16 * len(n['lines']) for n in neighbours)
        for n in neighbours:
            n['h'], n['inset'] = tallest, (tallest - 22 - 16 * len(n['lines'])) / 2
        return self

    def edge(self, a, b, label=None, kind='solid', via=None):
        """Route via the gap between the named columns when a direct arrow would cross a box."""
        self.edges.append((a, b, label, kind, via))
        return self

    def group(self, label, names, pad=9, below=False):
        """A dashed frame around boxes, labelled at its top, or at its bottom where arrows enter from above."""
        self.groups.append((label, names, pad, below))
        return self

    def _frame(self, names, pad, below):
        members = [self.nodes[name] for name in names]
        x0 = min(n['x'] for n in members) - pad
        y0 = min(n['y'] for n in members) - pad - (0 if below else 14)
        x1 = max(n['x'] + n['w'] for n in members) + pad
        y1 = max(n['y'] + n['h'] for n in members) + pad + (14 if below else 0)
        return x0, y0, x1, y1

    def svg(self, theme):
        c = THEMES[theme]
        boxes = list(self.nodes.values())
        right = max(n['x'] + n['w'] for n in boxes) + 24
        bottom = max(n['y'] + n['h'] for n in boxes) + 24
        top = min(n['y'] for n in boxes) - 28
        parts = []
        for label, names, pad, below in self.groups:
            x0, y0, x1, y1 = self._frame(names, pad, below)
            top, right, bottom = min(top, y0 - 12), max(right, x1 + 12), max(bottom, y1 + 12)
            parts.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" rx="10" fill="none" '
                         f'stroke="{c["group"]}" stroke-width="1.25" stroke-dasharray="4 4"/>')
            parts.append(f'<text x="{x0 + 10}" y="{y1 - 6 if below else y0 + 15}" font-size="11" font-weight="600" '
                         f'letter-spacing="0.06em" fill="{c["group_text"]}">{html.escape(label.upper())}</text>')
        parts.extend(self._edge(self.nodes[a], self.nodes[b], label, kind, via, c, theme)
                     for a, b, label, kind, via in self.edges)
        parts.extend(self._box(n, c) for n in boxes)
        marker = (f'<defs><marker id="arrow-{self.key}-{theme}" viewBox="0 0 10 10" refX="9" refY="5" '
                  f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                  f'<path d="M0 1 L9 5 L0 9 z" fill="{c["line"]}"/></marker></defs>')
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {top:g} {right:g} {bottom - top:g}" '
                f'width="{right:g}" height="{bottom - top:g}" font-family="{FONT}" role="img" '
                f'aria-label="{html.escape(self.alt)}">{marker}{"".join(parts)}</svg>\n')

    @staticmethod
    def _box(n, c):
        kind = n['kind']
        fill, stroke, text, sub, dash = c['box'], c['box_line'], c['text'], c['muted'], ''
        if kind == 'accent':
            fill, stroke = c['accent_box'], c['accent']
        elif kind == 'end':
            fill, stroke, text, sub = c['end_box'], c['end_box'], c['end_text'], c['end_text']
        elif kind == 'quiet':
            fill, dash = c['quiet_box'], ' stroke-dasharray="4 3"'
        radius = n['h'] / 2 if kind == 'end' else 8
        out = [f'<rect x="{n["x"]:g}" y="{n["y"]:g}" width="{n["w"]:g}" height="{n["h"]:g}" rx="{radius:g}" '
               f'fill="{fill}" stroke="{stroke}" stroke-width="1.25"{dash}/>']
        cx = n['x'] + n['w'] / 2
        for index, line in enumerate(n['lines']):
            y = n['y'] + n['inset'] + 25 + 16 * index
            mono = line.startswith('`') and line.endswith('`')
            body = html.escape(line.strip('`'))
            if index == 0:
                out.append(f'<text x="{cx:g}" y="{y:g}" text-anchor="middle" font-size="13.5" font-weight="600" '
                           f'fill="{text}">{body}</text>')
            else:
                family = f' font-family="{MONO}"' if mono else ''
                out.append(f'<text x="{cx:g}" y="{y:g}" text-anchor="middle" font-size="{11 if mono else 11.5}"'
                           f'{family} fill="{sub}">{body}</text>')
        return ''.join(out)

    def _gap(self, left, right):
        """The x halfway across the gap between two grid columns."""
        return 24 + (left * (self.box + GAP) + self.box + right * (self.box + GAP)) / 2

    def _edge(self, a, b, label, kind, via, c, theme):
        ax, ay = a['x'] + a['w'], a['y'] + a['h'] / 2
        bx, by = b['x'], b['y'] + b['h'] / 2
        dash = ' stroke-dasharray="5 4"' if kind in ('dashed', 'back') else ''
        anchor = 'middle'
        if kind == 'down':
            ax, ay, bx, by = a['x'] + a['w'] / 2, a['y'] + a['h'], b['x'] + b['w'] / 2, b['y']
            path = f'M{ax:g} {ay:g} V{(ay + by) / 2:g} H{bx:g} V{by - 1:g}'
            lx, ly, anchor = bx + 7, by - 7, 'start'
        elif kind == 'up':
            ax, ay, bx, by = a['x'] + a['w'] / 2, a['y'], b['x'] + b['w'] / 2, b['y'] + b['h']
            path = f'M{ax:g} {ay:g} V{(ay + by) / 2:g} H{bx:g} V{by + 1:g}'
            lx, ly, anchor = bx + 7, by + 15, 'start'
        elif kind == 'left':
            ax, bx = a['x'], b['x'] + b['w']
            mid = self._gap(*via) if via else (ax + bx) / 2
            path = f'M{ax:g} {ay:g} H{mid:g} V{by:g} H{bx + 1:g}'
            lx, ly = mid, by - 7
        elif kind == 'back':
            ax, ay, bx, by = a['x'] + a['w'] / 2, a['y'] + a['h'], b['x'] + b['w'] / 2, b['y'] + b['h']
            low = max(ay, by) + 22
            path = f'M{ax:g} {ay:g} V{low:g} H{bx:g} V{by + 1:g}'
            lx, ly = (ax + bx) / 2, low - 6
        elif abs(ay - by) < 1:
            path = f'M{ax:g} {ay:g} H{bx - 1:g}'
            lx, ly = (ax + bx) / 2, ay - 7
        else:
            mid = self._gap(*via) if via else ax + (bx - ax) / 2
            path = f'M{ax:g} {ay:g} H{mid:g} V{by:g} H{bx - 1:g}'
            lx, ly = mid + (bx - mid) / 2, by - 7
        out = (f'<path d="{path}" fill="none" stroke="{c["line"]}" stroke-width="1.25"{dash} '
               f'marker-end="url(#arrow-{self.key}-{theme})"/>')
        if label:
            out += (f'<text x="{lx:g}" y="{ly:g}" text-anchor="{anchor}" font-size="11" fill="{c["muted"]}" '
                    f'font-style="italic">{html.escape(label)}</text>')
        return out


def diagrams() -> list[Diagram]:
    """Every diagram, with the page that embeds it."""
    return [
        _overview_diagram(), _scope_diagram(), _system_diagram(), _search_diagram(), _candidates_diagram(),
        _ingest_diagram(), _corrections_diagram(), _stores_diagram(), _restore_diagram(), _moving_diagram(),
        _sync_diagram(), _saving_diagram(), _updating_diagram(), _keys_diagram(), _erasing_diagram(),
    ]


def _overview_diagram() -> Diagram:
    overview = Diagram(
        'overview', 'docs/how-daecore-works.md',
        'Your agent apps, such as Claude Code and Codex, use one Daecore service on your device. It searches three '
        'kinds of record: saved memory, which agents chose to keep; agent memory, a synced copy of the notes Claude '
        'Code and Codex keep in their own files; and passages, which come from your documents. Your files and '
        'theirs stay where they are.', box=150)
    overview.node('apps', 0, 1.5, ['Your agent apps', 'Claude Code, Codex', 'and others'], 'end')
    overview.node('daecore', 1, 1.5, ['Daecore', 'one service on', 'your device'], 'accent')
    overview.node('saved', 2, 0, ['Saved memory', 'what agents', 'chose to keep'])
    overview.node('agent', 2, 1.5, ['Agent memory', 'a synced copy', 'of their notes'])
    overview.node('passages', 2, 3, ['Passages', 'pieces of', 'your documents'])
    overview.node('notes', 3, 1.5, ['Their own notes', 'files of Claude Code', 'and Codex'], 'quiet')
    overview.node('files', 3, 3, ['Your documents', 'stay in', 'your folders'], 'quiet')
    overview.edge('apps', 'daecore')
    for kind in ('saved', 'agent', 'passages'):
        overview.edge('daecore', kind)
    overview.edge('notes', 'agent', kind='left').edge('files', 'passages', kind='left')
    return overview


def _scope_diagram() -> Diagram:
    scope = Diagram(
        'scope', 'docs/how-daecore-works.md',
        'What a question can find. A question in project A finds the documents of project A, and a question in '
        'project B finds those of project B. Both find the same shared memory: everything agents saved, and agent '
        'memory. A question can also ask for the documents of other projects.')
    scope.node('docs_a', 0, 0.5, ['Documents', 'of this project,', 'unless it asks more'])
    scope.node('ask_a', 1, 0.5, ['Question', 'an agent works', 'in this project'], 'end')
    scope.node('memory', 2.15, 0.5, ['Shared memory', 'saved memory and', 'agent memory'], 'accent')
    scope.node('ask_b', 3.3, 0.5, ['Question', 'an agent works', 'in this project'], 'end')
    scope.node('docs_b', 4.3, 0.5, ['Documents', 'of this project,', 'unless it asks more'])
    scope.edge('ask_a', 'docs_a', kind='left').edge('ask_a', 'memory')
    scope.edge('ask_b', 'docs_b').edge('ask_b', 'memory', kind='left')
    scope.group('Project A', ['docs_a', 'ask_a']).group('Project B', ['ask_b', 'docs_b'])
    return scope


def _search_diagram() -> Diagram:
    pool = int(constant('retrieval/channel_fusion.py', 'RERANK_MAX'))
    useful = round(constant('retrieval/prefix_selection.py', 'MIN_RESULT_USEFULNESS') * 100)
    floor = int(constant('retrieval/prefix_selection.py', 'FALLBACK_RESULTS'))
    ceiling = int(constant('retrieval/prefix_selection.py', 'MAX_SELECTED'))
    unconfirmed = int(constant('retrieval/prefix_selection.py', 'UNCONFIRMED_RESULTS'))
    automatic = int(constant('retrieval/prefix_selection.py', 'AUTOMATIC_EXTRA'))
    optional = int(constant('retrieval/prefix_selection.py', 'OPTIONAL_EXTRA'))
    search = Diagram(
        'search', 'docs/architecture/search.md',
        f'A question covers the project documents of its workspace and all memory, is searched by meaning and by words, '
        f'fused into one order of up to {pool} candidates. The reranker scores the full list or a shorter prefix '
        f'when time allows. With calibrated scores, results at {useful}% or higher are kept, up to {ceiling}, '
        f'with a minimum of {floor} when available. Within that limit, recall can include up to {automatic} close '
        f'matches and offer up to {optional} more on request. Without usable scores, up to {unconfirmed} return unconfirmed.')
    search.node('q', 0, 1, ['Question', 'project documents', '+ all memory'], 'end')
    search.node('meaning', 1, 0.25, ['Meaning search', 'query embedding'])
    search.node('words', 1, 1.75, ['Word search', 'keyword index'])
    search.node('fusion', 2, 1, ['Fusion', 'one shared order,', f'up to {pool} candidates'])
    search.node('rerank', 3, 1, ['Rerank', 'all or the top part', 'when time allows'])
    search.node('keep', 4, 0.25, ['Select in order', f'≥ {useful}% and up to', f'{automatic} close matches'], 'accent')
    search.node('fallback', 4, 1.75, ['Unconfirmed', 'no usable scores,', f'up to {unconfirmed} results'], 'quiet')
    search.node('reply', 5, 0.25, ['First reply', f'{floor} to {ceiling} results', 'when available'], 'end')
    search.node('more', 5, 1.75, ['Optional read', f'up to {optional} more,', 'same ranking'], 'accent')
    search.edge('reply', 'more', 'if offered', 'down')
    for a, b in (('q', 'meaning'), ('q', 'words'), ('meaning', 'fusion'),
                 ('words', 'fusion'), ('fusion', 'rerank'), ('rerank', 'keep'), ('keep', 'reply'),
                 ('fallback', 'reply')):
        search.edge(a, b)
    search.edge('rerank', 'fallback', kind='dashed')
    return search


def _candidates_diagram() -> Diagram:
    lane = int(constant('retrieval/channel_fusion.py', 'LANE_DEPTH'))
    pool = int(constant('retrieval/channel_fusion.py', 'RERANK_MAX'))
    forms = int(constant('retrieval/searcher.py', '_QUERY_VARIANT_MAX'))
    ladder = literal('retrieval/dense.py', '_HEAD_LADDER')
    head_max = int(constant('retrieval/dense.py', 'HEAD_MAX'))
    words = int(constant('retrieval/lexical.py', 'MAX_TERMS'))
    dimension = int(constant('model_ids.py', 'EMBEDDING_DIMENSION'))
    candidates = Diagram(
        'candidates', 'docs/architecture/search.md',
        f'Inside the candidate stage. The question is searched in up to {forms} forms, and both lanes read only '
        f'the eligible texts: in scope, current, one per exact text. The meaning lane compares a {dimension}-bit '
        f'sign code of every eligible text with the query, keeps the {ladder[0][1]:,} to {head_max:,} closest, '
        f'rescores those with their stored vectors and passes on its best {lane} for each form. The word lane takes '
        f'the first {words} distinct words of each form, reads the keyword index, which is stored encrypted, scores '
        f'every eligible match with exact BM25 and passes on its best {lane} for each form. Fusion merges the lists '
        f'by rank into one order of up to {pool} candidates.')
    candidates.node('forms', 0, 1.1, ['Question', f'and up to {forms - 1}', 'subquestions'], 'end')
    candidates.node('eligible', 1, 1.1, ['Eligible texts', 'in scope, current,', 'one per exact text'])
    candidates.node('scan', 2, 0.2, ['Code scan', f'{dimension}-bit sign code', 'of every eligible text'], 'accent')
    candidates.node('head', 3, 0.2, ['Shortlist', f'the {ladder[0][1]:,} to {head_max:,}', 'closest texts'])
    candidates.node('rescore', 4, 0.2, ['Rescore', 'stored vectors;', f'best {lane} per form'])
    candidates.node('terms', 2, 2, ['Query words', f'first {words} distinct', 'words of each form'])
    candidates.node('index', 3, 2, ['Keyword index', 'stored encrypted,', 'no plaintext files'])
    candidates.node('bm25', 4, 2, ['Exact BM25', 'every eligible match;', f'best {lane} per form'])
    candidates.node('fusion', 5, 1.1, ['Fusion', 'one shared order,', f'up to {pool} kept'], 'end')
    for a, b in (('forms', 'eligible'), ('eligible', 'scan'), ('scan', 'head'), ('head', 'rescore'),
                 ('rescore', 'fusion'), ('eligible', 'terms'), ('terms', 'index'), ('index', 'bm25'),
                 ('bm25', 'fusion')):
        candidates.edge(a, b)
    candidates.group('Meaning lane', ['scan', 'head', 'rescore'])
    candidates.group('Word lane', ['terms', 'index', 'bm25'])
    return candidates


def _system_diagram() -> Diagram:
    grace = int(constant('daemon/attachments.py', 'FINAL_DETACH_GRACE_SEC'))
    system = Diagram(
        'system', 'docs/architecture/README.md',
        f'The parts of a running installation. Each agent app starts a relay, which speaks MCP over stdio to the '
        f'app and reaches the service over loopback with pinned TLS; the command line reaches the service the '
        f'same way, without a relay. One service per installation runs the tools, saved memory, indexing and '
        f'search, starts on demand and stops {grace} seconds after its last connection ends. Memory writes the '
        f'encrypted saved-memory store, and the encrypted index holds a copy of saved memory beside the passages '
        f'indexing takes from your files. Search reads the index. Search and indexing use the model workers, one '
        f'for GPU sessions and one for CPU sessions, and indexing sends PDF, Word, PowerPoint and HTML files to '
        f'a sandboxed decoder with time and memory limits; both are child processes of the service.', box=136)
    top, middle, below, workers = 0.3, 1.9, 3.5, 5.1
    system.node('agent', 0, top, ['Agent app', 'Claude Code, Codex', 'and others'], 'end')
    system.node('relay', 1.15, top, ['Relay', 'MCP over stdio in,', 'pinned TLS out'])
    system.node('cli', 1.15, middle, ['Command line', '`daecore search`', 'asks the service'], 'end')
    system.node('files', 1.15, below, ['Your files', 'in each workspace,', 'read for indexing'], 'end')
    system.node('tools', 2.3, top, ['Tools', 'checks each request,', 'runs it to a deadline'], 'accent')
    system.node('memory', 3.3, top, ['Memory', 'saves, corrections,', 'publication'])
    system.node('search', 3.3, middle, ['Search', 'candidates, rerank,', 'selection'])
    system.node('indexing', 2.3, below, ['Indexing', 'watches your files,', 'updates the index'])
    system.node('decoder', 2.3, workers, ['Decoder', 'PDF, Word, PowerPoint', 'and HTML, sandboxed'])
    system.node('models', 4.6, workers, ['Model workers', 'one GPU, one CPU:', 'embedding, reranking'])
    system.node('store', 4.6, top, ['Saved memory', 'encrypted store,', 'the source of truth'])
    system.node('index', 4.6, middle, ['Index', 'encrypted,', 'rebuilt when needed'])
    for a, b in (('agent', 'relay'), ('relay', 'tools'), ('cli', 'tools'), ('tools', 'memory'), ('tools', 'search'),
                 ('memory', 'store'), ('search', 'index'), ('search', 'models'), ('files', 'indexing')):
        system.edge(a, b)
    system.edge('store', 'index', 'a copy', 'down')
    system.edge('indexing', 'index', via=(3.3, 4.6)).edge('indexing', 'models', via=(3.3, 4.6))
    system.edge('indexing', 'decoder', kind='down')
    system.group('One service per installation', ['tools', 'memory', 'search', 'indexing'])
    system.group('Encrypted stores', ['store', 'index'])
    system.group('Child processes of the service', ['decoder', 'models'], below=True)
    return system


def _ingest_diagram() -> Diagram:
    ingest = Diagram(
        'ingest', 'docs/architecture/documents.md',
        'The path of one file into the index. An edit, a sweep, a build or daecore sync marks an eligible file due, '
        'and its bytes are read once and fingerprinted; bytes already indexed under the same reader need no more '
        'work. A reader in the service reads text and record files, and a sandboxed decoder reads PDF, Word, '
        'PowerPoint and HTML. After a good read the packer cuts the document into passages within the token '
        "limit, and one transaction writes the passages, the stored document and the file's record; a failed "
        'read is recorded the same way, without packing. The file is then indexed, left out for a reason in the '
        'file itself, or tried again later while its last good passages stay searchable.')
    flow, lane, low = 0.3, 1.8, 3.5
    ingest.node('due', 0, flow, ['Due file', 'an edit, a sweep,', 'a build or sync'], 'end')
    ingest.node('read', 1, flow, ['Read once', 'bytes fingerprinted', 'as they are read'])
    ingest.node('reader', 2, flow, ['Reader', 'text and record', 'files, in service'])
    ingest.node('pack', 3, flow, ['Pack', 'after a good read:', 'passages within', 'the token limit'])
    ingest.node('commit', 4, flow, ['One transaction', 'passages, document', "and the file's record"], 'accent')
    ingest.node('indexed', 5, flow, ['Indexed', 'its passages', 'are searchable'], 'end')
    ingest.node('decoder', 2, lane, ['Decoder', 'PDF, Word,', 'PowerPoint, HTML;', 'sandboxed'])
    ingest.node('left', 5, lane, ['Left out', 'for a reason in', 'the file itself'], 'quiet')
    ingest.node('reused', 1, low, ['Unchanged', 'same bytes, same', 'reader: no work'], 'quiet')
    ingest.node('retry', 5, low, ['Tried again later', 'last good passages', 'stay searchable'], 'quiet')
    for a, b in (('due', 'read'), ('read', 'reader'), ('read', 'decoder'), ('reader', 'pack'), ('decoder', 'pack'),
                 ('pack', 'commit'), ('commit', 'indexed'), ('commit', 'left'), ('commit', 'retry')):
        ingest.edge(a, b)
    ingest.edge('read', 'reused', kind='down')
    return ingest


def _stores_diagram() -> Diagram:
    stores = Diagram(
        'stores', 'docs/architecture/storage.md',
        'The files of your workspaces, the memory files of Claude Code and Codex, and saved memory are the '
        'originals, and the index is built from them. The store of saved memory also keeps agent memory, the '
        'synced copy of those memory files. A full build writes a new file beside the index in use and checks it. '
        'Searches switch to it only after the check, and the index before it is kept for about a day. A build that '
        'fails the check is set aside, and the index in use stays. When one of your files changes, the index in use '
        'is updated. A backup holds saved memory, agent memory and what opens them, and no index.', box=150)
    first, chain, side, last = 0.3, 1.8, 3.3, 4.8
    stores.node('files', 0, first, ['Your files', 'stay in your folders'])
    stores.node('agents', 0, chain, ['Memory files', 'of Claude Code', 'and Codex'])
    stores.node('memory', 0, side, ['Saved memory', 'encrypted, and on disk', 'before a save succeeds'])
    stores.node('backup', 0, last, ['Backup', 'of this store,', 'without the index'], 'quiet')
    stores.node('build', 1.15, chain, ['Full build', 'a new file beside', 'the index in use'])
    stores.node('check', 2.15, chain, ['Check', 'its content, and that', 'all of it is encrypted'], 'accent')
    stores.node('index', 3.15, chain, ['Index in use', 'encrypted; this is', 'what a search reads'], 'end')
    stores.node('failed', 2.15, side, ['Set aside', 'the index in use', 'stays'], 'quiet')
    stores.node('before', 3.15, first, ['Index before it', 'kept about a day'], 'quiet')
    stores.node('update', 3.15, side, ['One file changed', 'only its passages', 'are replaced'], 'quiet')
    for a, b in (('files', 'build'), ('agents', 'build'), ('memory', 'build'), ('build', 'check'), ('check', 'index')):
        stores.edge(a, b)
    stores.edge('agents', 'memory', 'agent memory', 'down').edge('memory', 'backup', kind='down')
    stores.edge('check', 'failed', 'if it fails', 'down').edge('index', 'before', kind='up')
    stores.edge('update', 'index', kind='up')
    stores.group('Originals', ['files', 'agents', 'memory'])
    return stores


def _corrections_diagram() -> Diagram:
    corrections = Diagram(
        'corrections', 'docs/architecture/memory.md',
        'An agent corrects a saved memory with a reason. The replacement becomes the memory recall returns, the '
        'earlier version is kept and linked in its history with the reason, and the correction can be undone. A '
        'correction can also retire a memory without a replacement or merge several into one.', box=150)
    corrections.node('old', 0, 0.5, ['Saved memory', 'the claim as', 'first saved'])
    corrections.node('fix', 1, 0.5, ['Correction', '`correct_memory`', 'with a reason'], 'accent')
    corrections.node('new', 2, 0.5, ['Current memory', 'the replacement,', 'what recall returns'])
    corrections.node('history', 2, 2.4, ['History', 'earlier version kept,', 'linked, with the reason'], 'quiet')
    corrections.node('ops', 0, 2.4, ['Other corrections', 'retire: no replacement', 'merge: many into one'],
                     'quiet')
    corrections.edge('old', 'fix').edge('fix', 'new').edge('new', 'history', kind='down')
    corrections.edge('fix', 'old', 'undo: revert_correction', 'back')
    return corrections


def _restore_diagram() -> Diagram:
    restore = Diagram(
        'restore', 'docs/architecture/storage.md',
        'Restoring a backup: a preview checks it without changing anything; after approval, which is '
        'rechecked, Daecore stops, its saved memory is replaced, the index is built again and checked, and Daecore '
        'reopens with memory and index matching. If any step after approval fails, the restore rolls back.')
    restore.node('cp', 0, 0.5, ['Backup', '`memory backup`', 'or automatic'], 'end')
    restore.node('preview', 1, 0.5, ['Preview', 'checks it,', 'changes nothing'])
    restore.node('approve', 2, 0.5, ['Approve', 'rechecked before', 'anything changes'], 'accent')
    restore.node('replace', 3, 0.5, ['Replace', 'all saved memory,', 'Daecore stopped'])
    restore.node('rebuild', 4, 0.5, ['Rebuild index', 'and check it'])
    restore.node('open', 5, 0.5, ['Reopen', 'with memory and', 'index matching'], 'end')
    restore.node('rollback', 3.5, 2, ['Roll back', 'if any step after', 'approval fails'], 'quiet')
    for a, b in (('cp', 'preview'), ('preview', 'approve'), ('approve', 'replace'), ('replace', 'rebuild'),
                 ('rebuild', 'open')):
        restore.edge(a, b)
    restore.edge('replace', 'rollback', kind='down').edge('rebuild', 'rollback', kind='down')
    return restore


def _moving_diagram() -> Diagram:
    moving = Diagram(
        'moving', 'docs/moving.md',
        'On this device, export saves your memories to an encrypted file and shows a six-word code once; keep '
        'the two apart. On the other device, import asks for the code, previews the counts, adds the memories '
        "after approval, keeping that device's copy of any exact match, and offers to link projects to local "
        'folders.')
    moving.node('export', 0, 0.5, ['Export', '`memory export`'])
    moving.node('file', 1, 0.5, ['File + code', 'keep the six-word', 'code separate'], 'accent')
    moving.node('import', 2, 0.5, ['Import', '`memory import`', 'enter the code'])
    moving.node('preview', 3, 0.5, ['Preview', 'see the counts,', 'then approve'])
    moving.node('added', 4, 0.5, ['Memories added', 'exact matches keep', "this device's copy"])
    moving.node('link', 5, 0.5, ['Link projects', 'to local folders'], 'end')
    for a, b in (('export', 'file'), ('file', 'import'), ('import', 'preview'), ('preview', 'added'),
                 ('added', 'link')):
        moving.edge(a, b)
    moving.group('This device', ['export'])
    moving.group('Other device', ['import', 'preview', 'added', 'link'])
    return moving


def _sync_diagram() -> Diagram:
    sync = Diagram(
        'sync', 'docs/agent-memory.md',
        'Claude Code and Codex keep their own memory files. Once connected, by your consent or by adding a '
        "workspace, Daecore keeps a copy in sync, called agent memory, that agents can search in every project. "
        'Disconnecting removes the copy; the original files stay untouched.', box=150)
    sync.node('files', 0, 0.5, ['Memory files', 'Claude Code, Codex,', 'owned by each app'], 'end')
    sync.node('consent', 1, 0.5, ['Connect', 'with your consent, or', 'by adding its workspace'], 'accent')
    sync.node('copy', 2, 0.5, ['Agent memory', "Daecore's copy,", 'kept in sync'])
    sync.node('search', 3, 0.5, ['Searchable', 'by every agent,', 'in every project'], 'end')
    sync.node('gone', 2, 2, ['Disconnect', 'removes the copy;', 'files stay'], 'quiet')
    sync.edge('files', 'consent').edge('consent', 'copy').edge('copy', 'search').edge('copy', 'gone', kind='down')
    return sync


def _saving_diagram() -> Diagram:
    shown = int(constant('server/reads/write_reply.py', 'RELATED_SHOWN'))
    cosine = constant('server/reads/write_reply.py', 'RELATED_MIN_COSINE')
    saving = Diagram(
        'saving', 'docs/architecture/memory.md',
        'A save commits the record, its history and its search task together. The reply gives its ID for '
        'immediate inspection. The worker updates the index so searches can rank the memory. A failed index '
        f'update is retried and the save stands. The reply can also list up to {shown} indexed memories with '
        f'cosine similarity of at least {cosine:.2f}.')
    saving.box = 150
    saving.node('remember', 0, 0.5, ['Save', '`remember`'], 'end')
    saving.node('commit', 1, 0.5, ['Commit', 'record, history and', 'search task together'], 'accent')
    saving.node('saved', 2, 0.5, ['Saved', 'the reply gives', 'its ID'])
    saving.node('publish', 3, 0.5, ['Publish', 'a background worker', 'updates the index'])
    saving.node('ranked', 4, 0.5, ['Searchable', 'in ranked results'], 'end')
    saving.node('related', 1, 2, ['Related memories', f'up to {shown} with', f'cosine ≥ {cosine:.2f}'], 'quiet')
    saving.node('inspect', 2, 2, ['Read by ID', '`inspect`', 'reads it at once'], 'quiet')
    saving.node('retry', 3, 2, ['Retried', 'if the index fails;', 'the save stands'], 'quiet')
    saving.edge('remember', 'commit').edge('commit', 'saved').edge('saved', 'publish').edge('publish', 'ranked')
    saving.edge('saved', 'inspect', kind='down').edge('publish', 'retry', kind='down').edge('saved', 'related', kind='down')
    return saving


def _updating_diagram() -> Diagram:
    updating = Diagram(
        'updating', 'docs/install.md',
        'Daecore prepares and checks the new version. It tests a real search when the installation can serve '
        'one and records the reason for a skip. A successful check allows the switch. A failed check keeps '
        'the previous version.')
    updating.box = 150
    updating.node('update', 0, 0.5, ['Update', '`daecore update`'], 'end')
    updating.node('prepare', 1, 0.5, ['Prepare', 'the new version', 'beside the old one'])
    updating.node('verify', 2, 0.5, ['Check', 'the new version'])
    updating.node('test', 3, 0.5, ['Check search', 'run a search or', 'record why skipped'], 'accent')
    updating.node('switch', 4, 0.5, ['Switch', 'agents use the', 'new version'], 'end')
    updating.node('keep', 3, 2, ['Keep the old one', 'the previous version', 'stays in use'], 'quiet')
    updating.edge('update', 'prepare').edge('prepare', 'verify').edge('verify', 'test').edge('test', 'switch')
    updating.edge('test', 'keep', 'if it fails', 'down')
    return updating


def _keys_diagram() -> Diagram:
    keys = Diagram(
        'keys', 'docs/privacy-and-security.md',
        "One master key per installation, kept in the operating system's key store under your user account: "
        'Windows DPAPI or Credential Manager, the macOS Keychain, or a Linux desktop keyring. From it Daecore derives '
        'a separate key for saved memory, the index, backups, export staging and query logs. Your files, agent '
        "apps' memory files, settings, model caches and some diagnostic logs are not encrypted by Daecore.")
    keys.node('store', 0, 0, ['OS key store', 'DPAPI, Keychain', 'or Linux keyring'], 'end')
    keys.node('master', 1, 0, ['Master key', 'one per installation,', 'checked against data'], 'accent')
    keys.node('memory', 1, 2, ['Saved memory', 'its database'])
    keys.node('index', 2, 2, ['Index', 'search data'])
    keys.node('checkpoints', 3, 2, ['Backups', 'of saved memory'])
    keys.node('staging', 4, 2, ['Export staging', 'during an export'])
    keys.node('queries', 5, 2, ['Query logs', 'each entry encrypted'])
    keys.node('plain', 3.5, 0, ['Not encrypted', 'your files, agent', 'memory files,', 'settings, caches'], 'quiet')
    keys.edge('store', 'master').edge('master', 'memory', 'a key each', 'down')
    for name in ('index', 'checkpoints', 'staging', 'queries'):
        keys.edge('master', name, kind='down')
    return keys


def _erasing_diagram() -> Diagram:
    hours = int(constant('memory/canonical/erasure_ledger/_records.py', 'FORGET_DELAY'))
    erasing = Diagram(
        'erasing', 'docs/erasure.md',
        f'Erasing a memory. A preview changes nothing. When you approve, the selection is fixed and a wait of {hours} '
        'hours begins, in which you can undo the request and nothing is erased. Once erasing starts there is no way '
        'back: the memory goes, with all its older versions. Daecore keeps a record of the erasure, so that no '
        'restore or import brings the memory back.')
    erasing.node('preview', 0, 0.5, ['Preview', '`--dry-run`', 'changes nothing'], 'end')
    erasing.node('approve', 1, 0.5, ['Approve', 'the selection', 'is now fixed'])
    erasing.node('wait', 2, 0.5, [f'{hours}-hour wait', 'you can still', 'change your mind'], 'accent')
    erasing.node('start', 3, 0.5, ['Erasing starts', 'from here there is', 'no way back'])
    erasing.node('gone', 4, 0.5, ['Erased', 'with all its', 'older versions'], 'end')
    erasing.node('undo', 2, 2, ['Undo', '`forget undo`', 'nothing is erased'], 'quiet')
    erasing.node('record', 4, 2, ['Record kept', 'no restore or import', 'brings it back'], 'quiet')
    for a, b in (('preview', 'approve'), ('approve', 'wait'), ('wait', 'start'), ('start', 'gone')):
        erasing.edge(a, b)
    erasing.edge('wait', 'undo', kind='down').edge('gone', 'record', kind='down')
    return erasing


def rendered() -> dict[Path, bytes]:
    return {OUTPUT / f'{diagram.key}-{theme}.svg': diagram.svg(theme).encode('utf-8')
            for diagram in diagrams() for theme in THEMES}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--check', action='store_true', help='fail if a file is missing, stale or unexpected')
    args = parser.parse_args(argv)
    files = rendered()
    if args.check:
        stale = [path.name for path, data in files.items() if not path.is_file() or path.read_bytes() != data]
        extra = [path.name for path in OUTPUT.glob('*.svg') if path not in files]
        for name in stale + extra:
            print(f'out of date: assets/diagrams/{name}', file=sys.stderr)
        return 1 if stale or extra else 0
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path, data in files.items():
        path.write_bytes(data)
    print(f'wrote {len(files)} files to {OUTPUT.relative_to(ROOT).as_posix()}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
