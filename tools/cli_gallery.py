"""Render the CLI's real presentation code from fixtures, without installation I/O.

Run from a source checkout with PYTHONPATH=src. Captures remain plain; use a
terminal for color, live rows and the logo. ``live`` holds live rows for a
few seconds so their width and in-place repaint can be checked in a real
terminal. This previews appearance, not installation health. No command
handler, model or diagnostic campaign runs. Recovery examples read tiny
temporary metadata through the production owners, never an installed home.
"""
from __future__ import annotations

import argparse
import os
import sys
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from daecore import term  # noqa: E402
from daecore.cli.help_screens import render_front_door  # noqa: E402
from daecore.cli.parser.builder import build_parser  # noqa: E402
from daecore.daemon.update import progress as update_progress  # noqa: E402
from tools.cli_gallery_installation import (  # noqa: E402
    _restart_rows,
    capacity,
    disable,
    enable,
    failure,
    first_run,
    install_ends,
    not_set_up,
    recovery,
    refused,
    restart,
    setup,
    setup_ends,
    uninstall,
    update,
    version_notice,
)
from tools.cli_gallery_memory import (  # noqa: E402
    _answer_yes,
    backup,
    correct,
    forget,
    memory_export,
    memory_health,
    memory_import,
    preview,
    rebuild_word_index,
    remember,
    restore,
    restore_plan,
    revert,
)
from tools.cli_gallery_relocate import (  # noqa: E402
    relocate,
    relocate_preview,
    relocate_refused,
    relocate_rename_refused,
    relocate_renamed,
    relocate_restart_failed,
    relocate_waiting,
)


def _search_response():
    return SimpleNamespace(
        items=[{'reference': 'mem_' + 'a' * 64, 'rank': 1, 'kind': 'owned_memory',
                'usefulness_probability': .92, 'recorded_at': '2026-10-20T15:04:00Z', 'time_basis': 'recorded',
                'excerpt': 'Verify the changed behavior before committing. Keep failure and recovery evidence together.'},
               {'reference': 'corp_' + 'b' * 64, 'rank': 2, 'kind': 'corpus',
                'usefulness_probability': .86, 'recorded_at': '2026-10-18', 'time_basis': 'dated_in_document',
                'source_path': 'docs/release.md',
                'section_path': 'Verification', 'excerpt': 'A passing check proves only the behavior it exercises.'}],
        selection={'status': 'confident'}, notices=[], ranking={'reranker_state': 'served'},
    )


def search():
    from daecore.cli.commands.retrieval.search import _render_search

    _render_search(_search_response(), verbose=False)


def search_degraded():
    """A search whose reranker failed and that left out an unreadable memory: each cause is told once."""
    from daecore.cli.commands.retrieval.search import _render_search

    response = _search_response()
    response.items = [{**item, 'usefulness_probability': None} for item in response.items]
    response.selection = {'status': 'ranking_degraded'}
    response.ranking = {'reranker_state': 'degraded'}
    response.notices = [{'code': 'gpu_memory_insufficient', 'message': 'agent text'},
                        {'code': 'memory_channel_degraded', 'reason': 'memory_record_unreadable',
                         'message': 'agent text'}]
    _render_search(response, verbose=False)


def search_none():
    """No ranked match."""
    from daecore.cli.commands.retrieval.search import _render_search

    response = _search_response()
    response.items, response.selection = [], {'status': 'no_candidates'}
    _render_search(response, verbose=False)


def search_start():
    """A search that has to start Daecore first, as a terminal without animation shows it:
    each step that ran past its first second leaves one line, then the results follow.
    A pipe gets only the results; an animated terminal's loader leaves no row."""
    from unittest import mock

    from daecore.cli.commands.retrieval.search import _render_search
    from daecore.term import loader

    with mock.patch.dict(os.environ, {'NO_COLOR': '1'}):
        # As in `daecore search`, finding Daecore stopped replaces the first step within its
        # first second; the two steps after it are taken to have outlasted theirs.
        with mock.patch.object(loader, 'DELAY', 1.0), term.waiting('Searching') as flow:
            loader.DELAY = 0
            flow.stage('apply', 'Starting Daecore')
            flow.stage('apply', 'Searching')
        _render_search(_search_response(), verbose=False)


def cancelled():
    """Ctrl-C: a titled command's verdict, then a command without a title, which ends in one line."""
    try:
        with term.lifecycle(r'Adding C:\Users\person\atlas', stream=sys.stdout) as flow:
            flow.stage('apply', 'Indexing files')
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    term.reset_interrupt_receipt()
    term.cancelled('nothing was written', stream=sys.stdout)


def sources():
    from daecore.cli.commands.sources import render_sources
    from daecore.status.sources import FIXABLE_REFUSAL_REASONS

    rows = []
    for kind, family, display, ref, consent, count in [
            ('corpus', 'workspace', 'Atlas', 'atlas@1a2b3c4d', 'not_applicable', None),
            ('native', 'claude', 'Atlas', 'claude:atlas@5e6f7a8b', 'consented', 200),
            ('native', 'codex', 'Codex', 'codex:global@9c0d1e2f', 'consented', 66),
            ('native', 'claude', 'Claude Code', 'claude:unregistered@08a8ee61', 'unconsented', None)]:
        rows.append({'kind': kind, 'family': family, 'display_attribution': display, 'source_ref': ref,
                     'consent': consent, 'availability': 'available', 'paths': [f'/_/data/{ref.partition("@")[0]}'],
                     'lifecycle': 'available' if consent == 'unconsented' else 'current',
                     'enabled': 'disabled' if consent == 'unconsented' else 'enabled',
                     'imported_count': count, 'decisions_error': None,
                     'repair': f'daecore sync connect {ref}' if consent == 'unconsented' else None,
                     'indexed_count': 986 if kind == 'corpus' else count, 'searchable_files': 124,
                     **({'suggestions': {'copy': 2}} if kind == 'corpus' else {}),
                     'decisions': {'summary': {'walk_complete': True, 'last_sweep_at': None,
                                                'last_full_check_at': None, 'policy_owed': None},
                                   'entries': [{'source_path': 'notes/scan.pdf', 'lane': 'discovered',
                                                'source_name': None, 'verdict': 'left_out', 'pending': None,
                                                'attempt_cause': None, 'reason': 'unsupported',
                                                'kind': 'file', 'state': 'left_out', 'since': None,
                                                'cause': 'no extractable text', 'notes': {}, 'read_notes': [],
                                                'fix': FIXABLE_REFUSAL_REASONS['unsupported'],
                                                'passage_count': None, 'needs_attention': True}],
                                   'entry_scope': 'attention', 'remaining': 0, 'empty_files': 0,
                                   'entries_truncated': False} if kind == 'corpus' else None})
    render_sources({'policy': {'automatic': True}, 'sources': rows, 'sections': {},
                    'scope': {'workspace_id': None}, 'watcher': None, 'pending_unknown': False,
                    'complete': True, 'needs_action': True})


def status(*, verbose=False):
    from daecore.cli.commands.status.screen import render_status
    from daecore.model_ids import EMBEDDER_MODEL_ID, RERANKER_MODEL_ID
    from tests._helpers.recovery_gallery import DISPLAY_HOME, recovery_gallery
    from tests._helpers.status import status_snapshot

    snapshot = status_snapshot()
    memory = snapshot.inventory['memory']['data']
    memory['saved']['current'] = 982
    memory['returned_in_last_30_days'] = 84
    memory['saved']['retained'] = 982
    memory['imported']['usable'] = 266
    memory['imported']['retained'] = 266
    memory['providers'] = {'claude': {'name': 'Claude Code', 'usable': 200, 'retained': 200},
                           'codex': {'name': 'Codex', 'usable': 66, 'retained': 66}}
    memory['usable'] = 1248
    # Relative times only, so the screen reads the same in every time zone.
    tools = [{'name': name, 'calls': calls, 'duration_ms': calls * average} for name, calls, average in (
        ('inspect', 38, 51.0), ('recall', 21, 2900.0), ('remember', 16, 759.0))]
    usage = {'state': 'available', 'observed_at': 1_760_000_000.0, 'started_at': 1_759_000_000.0,
             'coverage': 'Recorded MCP calls only.',
             'recent': {'calls': 75, 'tools': 8, 'complete_window': True, 'errors': 0,
                        'recall_ms': {'calls': 14, 'median': 3010.0, 'slowest': 10200.0},
                        'last_call': {'at': 1_760_000_000.0 - 120, 'tool': 'recall'}},
             'all_time': {'calls': 75, 'duration_ms': sum(row['duration_ms'] for row in tools), 'by_tool': tools,
                          'by_outcome': [{'name': 'served', 'calls': 70}, {'name': 'refused', 'calls': 4},
                                         {'name': 'error', 'calls': 1}],
                          'by_agent': [{'name': 'claude-code', 'calls': 52}, {'name': 'codex-mcp-client', 'calls': 23}]}}
    operations = {'recent': [], 'gaps': False, 'active': None,
                  'last': {'daecore.cli.update': {'outcome': 'succeeded', 'recorded_at': None}}}
    roles = tuple({'role': role, 'model_id': model_id, 'state': 'ready'} for role, model_id in (
        ('embedder', EMBEDDER_MODEL_ID), ('reranker', RERANKER_MODEL_ID)))
    gpu = {'provider': 'CUDAExecutionProvider'}
    profile = {'mode': 'cuda', 'roles': {job: gpu for job in (
        'corpus_embedding', 'query_embedding', 'reranking')}}
    # Figures measured on a reference installation with three agent apps open, on its 8 GiB GPU.
    memory = {'total': {'processes': 6, 'measured_processes': 6, 'enumerated': True,
                        'private_bytes': 459 << 20, 'measured_bytes': 459 << 20},
              'service': {'processes': 1, 'private_bytes': 341 << 20, 'peak_bytes': 1024 << 20},
              'workers': {'processes': 2, 'private_bytes': 60 << 20, 'peak_bytes': 1229 << 20},
              'connections': {'processes': 3, 'private_bytes': 58 << 20, 'peak_bytes': 126 << 20},
              'gpu': {'used_bytes': 1843 << 20, 'total_bytes': 8 << 30}, 'committed_bytes': 6 << 30}
    # The workspace this folder belongs to, as the Service panel names it, beside the fixture home.
    workspaces = [{'workspace_id': snapshot.workspace.workspace_id, 'name': snapshot.workspace.name,
                   'root': str(DISPLAY_HOME.parent.parent / 'work' / 'repo'), 'disabled': False,
                   'availability': 'available'}]
    corpus = {'generation': 7, 'chunks': 986, 'files': 124, 'workspaces': [
        {'workspace_id': snapshot.workspace.workspace_id, 'files': 124, 'chunks': 986, 'flagged_files': 2,
         'state_counts': {'indexed': 124, 'out_of_date': 0, 'not_indexed_yet': 0, 'left_out': 0}}]}
    recovery = recovery_gallery()
    render_status(replace(snapshot, version='0.3.0', tool_usage=usage, operations=operations,
                          resources=recovery.resources, daecore_home=recovery.home.as_posix(), workspaces=workspaces,
                          inventory={**snapshot.inventory, 'corpus': {**snapshot.inventory['corpus'], 'data': corpus}},
                          daemon=replace(snapshot.daemon, execution_profile=profile, device='NVIDIA GeForce RTX 3060 Ti',
                                         attachments={'attachments': {'conversation': 2, 'operation': 0}},
                                         uptime_sec=18_840, process_memory=memory),
                          models=replace(snapshot.models, posture='ready', roles=roles),
                          live_updates={'corpus': {'state': 'active', 'queue_depth': 2, 'inflight': 1}}),
                  verbose=verbose)


def doctor(*, verbose=False):
    from dataclasses import replace

    from daecore.doctor.contracts import DoctorVerdict
    from daecore.doctor.findings import action_for_reason
    from daecore.doctor.progress import DoctorTimes
    from daecore.doctor.render import TITLE, render_human
    from tests._helpers.doctor import doctor_result

    checks = tuple(check for area in doctor_result().areas for check in area.checks)
    # One check after another, 0.4 s each.
    times = DoctorTimes({check.check_id: (index * 0.4, index * 0.4 + 0.4) for index, check in enumerate(checks)},
                        {'reading': 1.2, 'comparing': 0.6, 'saving': 0.3})
    # Every check passes; then a check that could not run, with its fix.
    unavailable = tuple(
        replace(check, verdict=DoctorVerdict.FAILED, available=False, reason_code='model_probe_unavailable',
                action=action_for_reason('model_probe_unavailable'))
        if check.check_id == 'models.inference.health' else check
        for check in checks)
    missing_recovery = tuple(
        replace(check, verdict=DoctorVerdict.FAILED, reason_code='recovery_checkpoint_missing',
                counts={'verified_checkpoints': 0, 'failed_attempts': 0},
                action=action_for_reason('recovery_checkpoint_missing'))
        if check.check_id == 'recovery.checkpoints.health' else check for check in checks)
    for result in (doctor_result(), doctor_result(checks=unavailable), doctor_result(checks=missing_recovery)):
        with term.lifecycle(TITLE, stream=sys.stdout) as flow:
            render_human(result, flow=flow, stream=sys.stdout, times=times, verbose=verbose)


def sync():
    """A catch-up with a source it could not fully read and one not yet connected."""
    from unittest import mock

    from daecore.cli.commands import sync as sync_command
    from daecore.cli.commands.sync import _emit_result, _lanes_to_result
    from daecore.sync.result import LaneResult

    lanes = [LaneResult(lane_id='ws-0a1b2c3d', family='corpus', source_ref='atlas@0a1b2c3d', ok=True,
                        detail='current'),
             LaneResult(lane_id='claude:atlas', family='native', source_ref='claude:atlas@5e6f7a8b', ok=False,
                        detail=r'C:\Users\person\.claude\projects\atlas\memory: '
                               'this memory folder could not be fully read',
                        repair='daecore sync'),
             LaneResult(lane_id='imported:codex', family='native', source_ref='codex', ok=True,
                        detail='available; not connected', next_action='daecore sync connect codex',
                        applicable=False)]
    # The sources as `daecore sources` would list them, which name each lane.
    rows = [{'source_id': 'ws-0a1b2c3d', 'kind': 'corpus', 'family': 'workspace', 'display_attribution': 'Atlas',
             'source_ref': 'atlas@0a1b2c3d'},
            {'source_id': 'src-claude', 'kind': 'native', 'family': 'claude', 'display_attribution': 'Atlas',
             'source_ref': 'claude:atlas@5e6f7a8b'},
            {'source_id': 'src-codex', 'kind': 'native', 'family': 'codex', 'display_attribution': 'Codex',
             'source_ref': 'codex'}]
    with mock.patch.object(sync_command, '_source_rows', lambda: rows), \
            term.lifecycle('Syncing sources', stream=sys.stdout) as flow:
        # The result as the catch-up builds it from its lanes.
        _emit_result(_lanes_to_result('manual', lanes, success=''), json_mode=False, flow=flow)


def errors():
    from daecore.term.verb_help import render_usage_error

    render_usage_error('daecore', "'serach' is not a daecore command", suggestion='search')
    term.precondition('Memory is not available', 'doctor')


def prompts():
    from daecore.term._questionary import CHECKLIST_INSTRUCTION, checklist_title
    from daecore.term.verb_help import help_text

    term.confirm('Apply the previewed changes?', input_fn=lambda: 'n')
    term.block('n')
    from daecore.cli.common import project_link_prompt

    term.confirm(project_link_prompt('Atlas (removed)', 'Atlas', 'same name'), input_fn=lambda: 'n')
    term.block('n')
    term.typed_confirm(r'Delete Daecore and all memory in C:\Users\person\.daecore? This cannot be undone.',
                       expected='PURGE', input_fn=lambda: 'cancel')
    term.block('cancel')
    term.header('Host checklist (static preview)')
    for selected, name, detail in [(True, 'Codex', 'Detected'), (False, 'Grok Build (Cursor)', 'Available')]:
        title = checklist_title(name, 'user', detail, name_width=19, meta_width=5)
        mark = term.glyph('●' if selected else '○')
        term.paragraph(mark + ' ' + ''.join(text for _role, text in title), indent=2)
    term.block(help_text(CHECKLIST_INSTRUCTION, stream=sys.stdout, indent=2))


def add():
    """`daecore add` at a terminal: the short review, its one question answered, the build's result line for the
    new workspace, then the verdict. The plan is typed here; the screen is the command's own."""
    from daecore.cli.commands import add as command
    from daecore.retrieval.build.workspace_progress import WorkspaceProgress
    from daecore.retrieval.ledger_comparison import SweepResult

    root = r'C:\Users\person\atlas'
    plan = SimpleNamespace(entry=SimpleNamespace(display_name='atlas', workspace_id='ws-0a1b2c3d', git_remote=None),
                           registry=SimpleNamespace(workspaces=()), is_update=False, document_count=124)
    report = {'groups': [], 'copies_only': 0, 'unexamined': 0, 'not_fully_compared': []}
    with command._flow(SimpleNamespace(), root, False, sys.stdout) as flow:
        flow.stage('resolved', 'Checking its files', detail=root)
        command._render_plan(plan, {'agent_memory': command._agent_memory_note()}, sys.stdout, report)
        command._ask(plan, report, flow, sys.stdout, assume_yes=False, input_fn=_answer_yes)
        flow.stage('apply', 'Adding the workspace', detail='atlas', settled='Workspace added')
        flow.stage('verify', 'Indexing its files', detail='atlas')
        with WorkspaceProgress('atlas', 1, 1, root, stream=sys.stdout) as watch:
            due = {f'notes/{index}.md': 'new' for index in range(124)}
            for index, key in enumerate(due, 1):
                watch.compare(index, len(due), key)
            watch.looked(SweepResult(due, {}, {}, True))
            watch.reads(len(due))
            for key in due:
                watch.turn(key)
                watch.turned(key, 'indexed')
        flow.finish('ready', detail="986 passages in workspace 'atlas'")


def add_moved():
    """`daecore add` on a folder that holds the files of a workspace whose own folder is gone: what it recognized,
    its question and the move's verdict."""
    from daecore.cli.commands import add as command
    from daecore.workspace.reattach import Likeness, ReattachPlan

    old, new = r'C:\Users\person\atlas', r'E:\work\atlas'
    plan = ReattachPlan('ws-0a1b2c3d', 'atlas', old, new, False, {}, {}, 'no git provenance', (),
                        Likeness(121, 124))
    with command._flow(SimpleNamespace(), new, False, sys.stdout) as flow:
        flow.stage('resolved', 'Checking its files', detail=new)
        command._render_plan(plan, {}, sys.stdout)
        command._ask(plan, None, flow, sys.stdout, assume_yes=False, input_fn=_answer_yes)
        flow.stage('apply', 'Moving the workspace', detail=new)
        flow.finish('ready', detail=f'it now lives at {new} (986 passages)')


def progress():
    """The shared loader and bar: transient inside a flow, one settled row outside."""
    with term.lifecycle(r'Adding C:\Users\person\atlas', stream=sys.stdout) as flow:
        flow.stage('apply', 'Indexing files', settled='Workspace files indexed')
        with term.task('Reading workspace files', stream=sys.stdout):
            pass
        with term.Progress('Indexing files', 2000, stream=sys.stdout) as bar:
            bar.update(2000)
        flow.finish('complete', title='Workspace ready', detail='2,000 files indexed')
    with term.task('Loading reranker', stream=sys.stdout):
        pass
    with term.Progress('Rebuilding the word index', 4, stream=sys.stdout) as bar:
        bar.update(4)


def live():
    """Live rows held long enough to watch: the install screen's loader, then the update's flow
    through several states, a bar, a standalone task."""
    import json
    import time

    from daecore import _handover

    screen = _handover.Screen()
    screen.work('Checking for updates')
    time.sleep(2.0)
    screen.title(r'Updating from C:\Users\person\daecore')
    screen.work('Installing')
    time.sleep(3.0)
    screen.done('Installed')
    term.continue_screen(json.dumps({'started': screen.started}))
    with (term.lifecycle(r'Updating from C:\Users\person\daecore', stream=sys.stdout) as flow,
          update_progress.numbered(flow)):
        for step, detail in ((update_progress.CHECK, None), (update_progress.PAUSE, 'waiting for running work to finish'),
                             (update_progress.SAVE, 'memories and settings'), (update_progress.SAVE, 'search index'),
                             (update_progress.PREPARE, 'search index')):
            update_progress.show(step, detail)
            time.sleep(2.0)
        with term.Progress('Rebuilding the search index', 400, stream=sys.stdout) as bar:
            for done in range(0, 401, 20):
                bar.update(done)
                time.sleep(0.15)
        update_progress.show(update_progress.TEST, 'running a real search')
        time.sleep(2.0)
        flow.finish('complete', title='Updated')
    with term.task('Loading reranker', stream=sys.stdout):
        time.sleep(2)


def refresh():
    """`daecore refresh --all`: the index rebuilt and published, then Daecore restarted to serve it."""
    from daecore.cli.commands.restart import _report_verified
    from daecore.cli.commands.retrieval import refresh_reporting, refresh_targets
    from daecore.retrieval.build.results import PublicationStatus

    with term.lifecycle(refresh_targets.title(SimpleNamespace(rebuild_global=True, cold=False)),
                        stream=sys.stdout) as flow:
        flow.stage('resolved', 'Planning the refresh', detail='all registered workspaces')
        flow.stage('apply', 'Updating the index', detail='all workspaces')
        _refreshed_workspaces()
        refresh_reporting.build_receipt({'chunk_count': 986, 'mode': 'full', 'cached': 940, 'embedded': 46,
                                         'metrics': {'vectors_reused_serving': 940}})
        flow.stage('apply', 'Restarting Daecore', detail='published generation serves immediately')
        child = term.child_flow(stream=sys.stdout)
        _restart_rows(child, running=True)
        _report_verified(child, was_running=True, lingering_pid=None, finish=False)
        refresh_reporting.verified_receipt(flow, chunk_count=986, restart_failed=False,
                                           status=PublicationStatus.from_result({}), finish=True)


def _find_files(finding, root: str, files: int, wait) -> None:
    folders = ('docs', 'docs/cli', 'docs/setup', 'notes')
    for index in range(files):
        finding.found(rf'{root}\{folders[index * len(folders) // files]}\{index}.md')
        wait(0.004)
    finding.close()


def _compare_files(watch, files: int, changed: int, wait) -> None:
    for index in range(1, files + 1):
        watch.compare(index, files, f'docs/{index}.md')
        wait(0.004)
    if changed:
        _index_changed_files(watch, changed, wait)


def _index_changed_files(watch, changed: int, wait) -> None:
    from daecore.retrieval.ledger_comparison import SweepResult

    due = {f'docs/new-{index}.md': 'new' for index in range(3)}
    due.update({f'docs/{index}.md': 'changed' for index in range(changed - 4)})
    due['docs/retired.md'] = 'gone'
    watch.looked(SweepResult(due, {}, {}, True))
    watch.reads(len(due))
    for index, key in enumerate(due):
        watch.turn(key)
        wait(3 if index == 14 else 0.1)  # one slow file stays named while it runs
        watch.turned(key, 'withdrawn' if key == 'docs/retired.md' else 'indexed')


def _refreshed_workspaces(*, pause: float = 0.0) -> None:
    """The build's own display fed a fixture's events: a workspace that changed, one that did not, then
    memory search. ``pause`` slows each step so the live rows can be watched in a terminal."""
    import time

    from daecore.retrieval.build.workspace_progress import WorkspaceProgress, report_memory_search

    def wait(scale=1.0):
        if pause:
            time.sleep(pause * scale)

    workspaces = ((r'C:\work\handbook', 'Handbook', 312, 32), (r'C:\work\research', 'Research', 1024, 0))
    for position, (root, name, files, _changed) in enumerate(workspaces, 1):
        _find_files(WorkspaceProgress(name, position, len(workspaces), root, stream=sys.stdout), root, files, wait)
    for position, (root, name, files, changed) in enumerate(workspaces, 1):
        with WorkspaceProgress(name, position, len(workspaces), root, stream=sys.stdout) as watch:
            _compare_files(watch, files, changed, wait)
    with term.Progress('Indexing memories', None, tally='indexed', heading=('Memory search', None),
                       settle=False, stream=sys.stdout) as memories:
        for count in range(0, 4216, 107):
            memories.update(count)
            wait(0.05)
    report_memory_search(4215, 130.0, stream=sys.stdout)


def refresh_live():
    """`daecore refresh --all` with its live rows held long enough to watch: each workspace's heading and
    row through finding files, looking for changes and indexing, then memory search."""
    with term.lifecycle('Refreshing every workspace', stream=sys.stdout) as flow:
        flow.stage('apply', 'Updating the index', detail='all workspaces')
        _refreshed_workspaces(pause=1.0)
        flow.finish('complete', title='Ready')


def help_all():
    """`daecore --help --all`: plain help plus the advanced commands and options."""
    parser = build_parser()
    parser.help_all = True
    parser.print_help()


def _listed_pages(parser, path=()):
    """Every command some help lists, with its parser, a group's own page before its members."""
    from daecore.cli.parser.visibility import (
        _GROUP_VISIBILITY,
        VisibilityClass,
        listed_with_all_help,
    )

    groups = [action for action in parser._actions if isinstance(action, argparse._SubParsersAction)]
    for name, page in (choice for group in groups for choice in group.choices.items()):
        command = (*path, name)
        if _GROUP_VISIBILITY[path][name] is VisibilityClass.OPERATOR or listed_with_all_help(' '.join(command)):
            yield command, page
        yield from _listed_pages(page, command)


def help_pages():
    """Each command's `--help` page, for every command some help lists; the root page has its own
    screens. A page that `--all` changes follows in that form too."""
    import io

    def rendered(page, show_all, stream=None):
        page.help_all = show_all
        page.print_help(file=stream)

    for command, page in _listed_pages(build_parser()):
        shown = None
        for show_all in (False, True):
            text = io.StringIO()
            rendered(page, show_all, text)
            if text.getvalue() == shown:
                continue
            shown = text.getvalue()
            term.header(f'daecore {" ".join(command)} --help' + (' --all' if show_all else ''))
            rendered(page, show_all)


SCREENS = {'front': render_front_door,
           'help': lambda: build_parser().print_help(), 'help-all': help_all, 'search': search,
           'search-start': search_start, 'search-degraded': search_degraded, 'search-none': search_none,
           'cancelled': cancelled,
           'sources': sources, 'status': status, 'status-verbose': lambda: status(verbose=True),
           'doctor': doctor, 'doctor-verbose': lambda: doctor(verbose=True), 'memory-health': memory_health,
           'restore': restore, 'restore-plan': restore_plan, 'export': memory_export, 'export-saved': lambda: memory_export(converted=0),
           'export-duplicates': lambda: memory_export(combined=6),
           'export-forget': lambda: memory_export(scheduled=True),
           'import': memory_import, 'import-mixed': lambda: memory_import(mixed=True),
           'import-low-space': lambda: memory_import(enough_space=False),
           'import-file-deleted': lambda: memory_import(finish='deleted'),
           'import-file-changed': lambda: memory_import(finish='changed'),
           'preview': preview, 'forget': forget, 'sync': sync, 'errors': errors, 'prompts': prompts,
           'add': add, 'add-moved': add_moved, 'update': update, 'recovery': recovery, 'failure': failure,
           'refused': refused, 'capacity': capacity, 'progress': progress, 'setup': setup, 'setup-ends': setup_ends,
           'first-run': first_run, 'install-ends': install_ends, 'not-set-up': not_set_up,
           'version-notice': version_notice,
           # One screen for each command the screens above leave out.
           'remember': remember, 'correct': correct, 'revert': revert, 'backup': backup,
           'rebuild-word-index': rebuild_word_index,
           'refresh': refresh, 'restart': restart, 'enable': enable, 'disable': disable,
           'relocate': relocate, 'relocate-waiting': relocate_waiting, 'relocate-renamed': relocate_renamed,
           'relocate-rename-refused': relocate_rename_refused,
           'relocate-restart-failed': relocate_restart_failed, 'relocate-refused': relocate_refused,
           'relocate-preview': relocate_preview, 'uninstall': uninstall, 'help-pages': help_pages}
# Timed demonstrations: never part of 'all' or the snapshot set.
DEMOS = {'live': live, 'refresh-live': refresh_live}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('screen', nargs='?', choices=['all', *SCREENS, *DEMOS], default='all')
    args = parser.parse_args()
    selected = SCREENS if args.screen == 'all' else {args.screen: {**SCREENS, **DEMOS}[args.screen]}
    for name, render in selected.items():
        term.header(f'Preview: {name}')
        # One destination keeps errors and previews in order in captured galleries.
        with redirect_stderr(sys.stdout):
            render()


if __name__ == '__main__':
    main()
