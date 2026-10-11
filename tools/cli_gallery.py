"""Render the CLI's real presentation code from fixtures, without installation I/O.

Run from a source checkout with PYTHONPATH=src. Captures remain plain; use a
terminal for color, live rails and the wordmark. This previews appearance, not
installation health. No command handler, model or diagnostic campaign runs.
"""
from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from daecore import term  # noqa: E402
from daecore.cli.help_screens import render_front_door  # noqa: E402
from daecore.cli.parser import build_parser  # noqa: E402


def search():
    from daecore.cli.commands.retrieval.search import _render_search

    response = SimpleNamespace(
        items=[{'reference': 'mem_' + 'a' * 64, 'rank': 1, 'kind': 'owned_memory',
                'usefulness_probability': .92,
                'excerpt': 'Verify the changed behavior before committing. Keep failure and recovery evidence together.'},
               {'reference': 'corp_' + 'b' * 64, 'rank': 2, 'kind': 'corpus',
                'usefulness_probability': .86, 'source_path': 'docs/release.md',
                'section_path': 'Verification', 'excerpt': 'A passing check proves only the behavior it exercises.'}],
        pending=[], selection={'status': 'confident'}, notices=[],
    )
    _render_search(response, verbose=False)


def sources():
    from daecore.cli.commands.sources import render_sources

    rows = []
    for kind, name, consent, count in [('corpus', 'Atlas', 'consented', None),
                                        ('native', 'codex:notes@example', 'unconsented', 0)]:
        rows.append({'kind': kind, 'source_ref': name, 'consent': consent,
                     'availability': 'available', 'lifecycle': 'current' if kind == 'corpus' else 'pending',
                     'enabled': 'enabled', 'imported_count': count, 'decisions_error': None,
                     'repair': f'daecore sync connect {name}' if kind == 'native' else None,
                     'decisions': {'summary': {'parser_files': 124, 'emitted_chunks': 986},
                                   'entries': [], 'entries_truncated': False} if kind == 'corpus' else None})
    render_sources({'policy': {'automatic': True}, 'sources': rows, 'sections': {},
                    'scope': {'workspace_id': None}, 'watcher': None, 'pending_unknown': False,
                    'complete': True, 'needs_action': False})


def status():
    from daecore.cli.commands.status import render_status
    from tests._helpers.status import status_snapshot

    snapshot = status_snapshot()
    memory = snapshot.inventory['memory']['data']
    memory['saved']['current'] = 982
    memory['saved']['retained'] = 982
    memory['saved']['active'] = 800
    memory['saved']['dormant'] = 182
    memory['imported']['usable'] = 266
    memory['imported']['retained'] = 266
    memory['usable'] = 1248
    render_status(replace(snapshot, models=replace(snapshot.models, posture='ready', roles=()),
                          live_updates={'corpus': {'state': 'active', 'queue_depth': 2, 'inflight': 1}}))


def doctor():
    from daecore.doctor.render import render_human
    from tests._helpers.doctor import doctor_result

    render_human(doctor_result())


def preview():
    from daecore.cli.commands.remove import _render_plan

    _render_plan(SimpleNamespace(entry=SimpleNamespace(root_path='C:/work/Atlas', availability='active'),
                                inventory=SimpleNamespace(chunk_count=986, documents=range(124))), 'Atlas')
    term.summary('Preview only; nothing changed')


def errors():
    from daecore.term.verb_help import render_usage_error

    render_usage_error('daecore', "'serach' is not a daecore command", suggestion='search')
    term.precondition('Memory is not available', 'doctor')


def prompts():
    from daecore.term._questionary import CHECKLIST_INSTRUCTION, checklist_title
    from daecore.term.verb_help import help_text

    term.confirm('Apply the previewed changes?', input_fn=lambda: 'n')
    term.block('n')
    term.typed_confirm('Confirm permanent erasure', expected='FORGET', input_fn=lambda: 'cancel')
    term.block('cancel')
    term.header('Host checklist (static preview)')
    for selected, name, detail in [(True, 'Codex', 'Detected'), (False, 'Cursor', 'Available')]:
        title = checklist_title(name, 'user', detail, name_width=8, meta_width=5)
        mark = term.glyph('●' if selected else '○')
        term.paragraph(mark + ' ' + ''.join(text for _role, text in title), indent=2)
    term.block(help_text(CHECKLIST_INSTRUCTION, stream=sys.stdout, indent=2))


def lifecycle():
    with term.lifecycle('Add workspace', stream=sys.stdout) as flow:
        flow.stage('resolved', 'Workspace resolved', detail='Atlas')
        flow.stage('approval', 'Approve workspace intake')
        flow.approval_granted(detail='Fixture approval; no files are changed')
        flow.stage('apply', 'Indexing files')
        flow.finish('complete', detail='986 file chunks indexed')


SCREENS = {'front': render_front_door,
           'help': lambda: build_parser().print_help(), 'search': search,
           'sources': sources, 'status': status, 'doctor': doctor,
           'preview': preview, 'errors': errors, 'prompts': prompts,
           'lifecycle': lifecycle, 'brand': term.brand_banner}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('screen', nargs='?', choices=['all', *SCREENS], default='all')
    args = parser.parse_args()
    selected = SCREENS if args.screen == 'all' else {args.screen: SCREENS[args.screen]}
    for name, render in selected.items():
        term.header(f'Preview: {name}')
        # One destination keeps errors and previews in order in captured galleries.
        with redirect_stderr(sys.stdout):
            render()


if __name__ == '__main__':
    main()
