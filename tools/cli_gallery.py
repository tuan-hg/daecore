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
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from daecore import term  # noqa: E402
from daecore.cli.commands.update.receipt import show_installation_check  # noqa: E402
from daecore.cli.help_screens import render_front_door  # noqa: E402
from daecore.cli.parser.builder import build_parser  # noqa: E402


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
    from daecore.cli.commands.status import render_status
    from daecore.model_ids import CLASSIFIER_MODEL_ID, EMBEDDER_MODEL_ID, RERANKER_MODEL_ID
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
        ('embedder', EMBEDDER_MODEL_ID), ('reranker', RERANKER_MODEL_ID), ('classifier', CLASSIFIER_MODEL_ID)))
    gpu = {'provider': 'CUDAExecutionProvider'}
    profile = {'mode': 'cuda', 'roles': {job: gpu for job in (
        'corpus_embedding', 'query_embedding', 'reranking', 'bulk_classification')}}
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
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import TITLE, DoctorTimes, render_human
    from tests._helpers.doctor import doctor_result

    checks = tuple(check for area in doctor_result().areas for check in area.checks)
    # One check after another, 0.4 s each.
    times = DoctorTimes({check.check_id: (index * 0.4, index * 0.4 + 0.4) for index, check in enumerate(checks)},
                        preparing=1.2, saving=0.3)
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


def memory_health():
    from daecore.cli.commands.memory.health import render_memory_health
    from tests._helpers.evidence_ids import mem_ref

    flagged = [{'id': mem_ref(f'flagged-{index}'), 'status': status, 'opening': opening,
                'last_returned_by_recall': None, 'times_returned_by_recall': 0, 'distinct_returns': 0}
               for index, (status, opening) in enumerate((
                   ('gone', 'The retry budget for writes is three…'),
                   ('changed', 'Recall reads the published index…'),
                   ('changed', 'Workspaces are added explicitly; setup…'),
                   ('changed', 'Backups are encrypted with the store key')))]
    render_memory_health({
        'observed_at': '2026-10-24T09:00:00-05:00',
        'code_references': {'state': 'available', 'flagged_memories': 0, 'recently_missing': 2, 'unchecked': 0, 'not_tracked': 0},
        'citations': {'state': 'available', 'memories': flagged,
                      'counts': {'needs_rechecking': 5, 'gone': 1, 'changed': 4, 'unresolved': 0, 'moved': 0, 'pending': 0,
                                 'current': 40, 'checked': 45}},
        'composition': {'state': 'available',
                        'saved': {'current': 982},
                        'imported': 266, 'providers': [{'name': 'Claude Code', 'count': 200},
                                                       {'name': 'Codex', 'count': 66}],
                        'usable': 1248, 'cited': 64},
        'recall_returns': {'state': 'available', 'returned_in_last_30_days': 84,
                           'shared': {'returned_to_another_app': 38, 'saved_and_returned_to_agent_apps': 120}},
        'age': {'state': 'available', 'buckets': [{'from_days': 0, 'to_days': 7, 'count': 120},
                                                  {'from_days': 7, 'to_days': 30, 'count': 310},
                                                  {'from_days': 30, 'to_days': 90, 'count': 552},
                                                  {'from_days': 90, 'to_days': None, 'count': 0}]},
        'clients': {'state': 'available', 'unknown': 402,
                    'counts': [{'name': 'claude-code', 'count': 320}, {'name': 'codex-mcp-client', 'count': 190},
                               {'name': 'operator', 'count': 61}, {'name': 'cursor-vscode', 'count': 9}]},
        'models': {'state': 'available', 'unknown': 610,
                   'counts': [{'name': 'claude-opus-5-5', 'count': 251}, {'name': 'gpt-6-astra', 'count': 121}]},
        'changes': {'state': 'available', 'days': 7,
                    'actions': {'created': 140, 'corrected': 31, 'cited': 22, 'annotated': 18, 'reaffirmed': 3}},
    })


def restore():
    """The real non-interactive picker: retained exclusions and selectable metadata."""
    import io
    from unittest import mock

    from daecore.cli.commands.memory import backup
    from tests._helpers.recovery_gallery import recovery_gallery

    recovery = recovery_gallery()
    engine = SimpleNamespace(managed_root=recovery.home / 'recovery' / 'checkpoints',
                             artifact_census=lambda **_kwargs: recovery.census)
    # Only input acquisition is replaced. The picker and all rendering stay real.
    with mock.patch.object(backup, '_checkpoint_engine', return_value=engine), mock.patch.object(sys, 'stdin', io.StringIO()):
        backup._pick_checkpoint(None, as_json=False)


def _file_preview(converted=24, combined=0):
    return SimpleNamespace(
        device_label='LAPTOP-OLD', created_at='2026-11-13T22:52:00Z',
        counts={'records': 1204 - combined, 'preserved_records': 1204 - converted, 'converted_native_records': converted,
                'combined_native_duplicates': combined, 'events': 1805, 'corrections': 2},
    )


def _answer_yes():
    term.emit_line('y', stream=sys.stdout)
    return 'y'


def memory_export(*, converted=24, combined=0, scheduled=False):
    from daecore.cli.commands.memory.transfer import FileScreen
    from daecore.transfer.contracts import ExportOutcome
    from daecore.transfer.export import ExportPreview
    from daecore.transfer.export_file import parse_code

    folder = PureWindowsPath('E:/')
    preview = ExportPreview(folder, _file_preview(converted, combined), 0, ('claude-code', 'codex') if converted else ())
    outcome = ExportOutcome(True, 'Export file saved', path=folder / 'daecore-memories-2026-11-13.daecore',
                            total_bytes=3565158)
    with FileScreen(stream=sys.stdout) as screen:
        screen.progress('Preparing saved memories', None)
        if scheduled:
            request = SimpleNamespace(scope={'kind': 'workspace', 'workspace_label': 'Atlas'}, status='pending',
                                      record_count=2, execute_after='2026-11-14T09:00:00Z')
            screen.approve_forget(request, input_fn=_answer_yes)
            screen.progress('Running permanent forgets', (1, 1))
            screen.progress('Preparing saved memories', None)
        screen.approve_export(preview, input_fn=_answer_yes)
        screen.progress('Writing the export file', (outcome.total_bytes, outcome.total_bytes))
        screen.saved(parse_code('amber lantern copper museum velvet pebble'), outcome)
        screen.finish(outcome)


def memory_import(*, mixed=False, finish='kept', enough_space=True):
    from dataclasses import replace

    from daecore.cli.commands.memory.transfer import FileScreen
    from daecore.disk_capacity import VolumeCapacity
    from daecore.transfer.capacity import space_detail
    from daecore.transfer.contracts import ImportOutcome
    from daecore.transfer.import_flow import ImportPreview

    manifest = _file_preview()
    skipped, kept, withheld, links = (6, 90, 24, 2) if mixed else (0, 0, 0, 0)
    added = manifest.counts['records'] - kept - skipped - withheld
    volume = VolumeCapacity(PureWindowsPath('C:/'), 800 << 20, (4096 if enough_space else 200) << 20)
    with FileScreen(stream=sys.stdout) as screen:
        screen.enter_code(1, None, read=lambda prompt, stream: term.emit_line(prompt, stream=stream))
        screen.progress('Checking the export file', None)
        if not enough_space:
            screen.finish(ImportOutcome(False, f'the import {space_detail(volume)}',
                                        refusal_code='insufficient_space'))
            return
        from daecore.workspace.project_links import ProjectOffer, ProjectTarget

        offers = (ProjectOffer('ws-old', 'Atlas (from LAPTOP-OLD)', 'same Git remote', (ProjectTarget('ws-local', 'Atlas', 'code.example/atlas'),)),) if mixed else ()
        screen.approve_import(ImportPreview(manifest, added, kept, skipped, withheld, links, (volume,), offers),
                              input_fn=_answer_yes)
        for offer in offers:
            screen.approve_link(offer, input_fn=_answer_yes)
        screen.progress('Updating search', None)
        screen.progress('Verifying saved memories', None)
        outcome = ImportOutcome(True, 'Saved memories added', exporting_device=manifest.device_label,
                                counts={'records': added}, verified=True)
        def answer_delete():
            answer = 'n' if finish == 'kept' else 'y'
            term.emit_line(answer, stream=sys.stdout)
            return answer

        screen.offer_delete(outcome, PureWindowsPath('E:/memories.daecore'), input_fn=answer_delete)
        screen.finish(replace(outcome, file_disposition=finish))


def preview():
    from daecore.cli.commands.remove import _UNCHANGED, _render_plan

    # A string path keeps one spelling on every platform.
    with term.lifecycle('Previewing removal of Atlas', stream=sys.stdout) as flow:
        _render_plan(SimpleNamespace(entry=SimpleNamespace(root_path=r'C:\work\Atlas', availability='active'),
                                    inventory=SimpleNamespace(chunk_count=986, documents=range(124))), 'Atlas',
                     stream=sys.stdout)
        flow.finish('complete', title='Preview only', detail=_UNCHANGED)


def _memory_id(number: int) -> str:
    return f'mem_{number}{"0a1b2c3d" * 8}'[:68]


def forget():
    """Scheduling permanent erasure: the impact under review, its question answered, then the verdict naming the
    request that undo takes."""
    from datetime import UTC, datetime

    from daecore.cli.commands.forget import _approve, _emit_schedule_receipt, _render_impact
    from daecore.memory.forget import short_request_ids
    from daecore.time_utils import calendar

    ids = tuple(_memory_id(index) for index in range(3))
    plan = SimpleNamespace(record_count=3, scope={'kind': 'record', 'reference': ids[0]}, direct_match_count=1,
                           historical_count=2, shared_origin_count=0, record_ids=ids, quarantined_count=0,
                           unattributable_held_count=0)
    with term.lifecycle('Scheduling permanent erasure', stream=sys.stdout) as flow:
        _render_impact(plan)
        _approve(plan, flow, assume_yes=False, input_fn=_answer_yes)
        request = 'fg_3f9c0d2e8a7b41c6905d1e2f3a4b5c6d'
        _emit_schedule_receipt(SimpleNamespace(request_id=request, record_count=3,
                                               execute_after=datetime(2026, 10, 21, 17, tzinfo=UTC)),
                               json_mode=False, show=calendar().show, flow=flow,
                               shown_id=short_request_ids([request])[request])


def sync():
    """A catch-up with a source it could not fully read and one not yet connected."""
    from unittest import mock

    from daecore.cli.commands import sync as sync_command
    from daecore.cli.commands.sync import _emit_result, _lanes_to_result
    from daecore.sync.result import LaneResult

    lanes = [LaneResult(lane_id='ws-0a1b2c3d', family='corpus', source_ref='atlas@0a1b2c3d', ok=True,
                        detail='current'),
             LaneResult(lane_id='claude:atlas', family='native', source_ref='claude:atlas@5e6f7a8b', ok=False,
                        detail='some memory folders could not be fully read',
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


def remember():
    """`daecore remember` saving a new memory from the command line."""
    from unittest import mock

    from daecore.cli.commands.memory.remember import _render_success
    from daecore.memory.records.remember import RememberDisposition
    from daecore.workspace import registry as workspace_registry

    saved = SimpleNamespace(
        disposition=RememberDisposition.CREATED, similar_memory_id=None, warnings=(),
        as_payload=lambda: {'memory_id': f'mem_{"0a1b2c3d" * 8}', 'workspace_id': 'ws-0a1b2c3d',
                            'origin_subtype': 'cli'})
    atlas = SimpleNamespace(workspace_id='ws-0a1b2c3d', display_name='atlas')
    registry = SimpleNamespace(workspaces=(atlas,), get={'ws-0a1b2c3d': atlas}.get)
    with mock.patch.object(workspace_registry, 'load_registry_cached', lambda: registry), \
            term.lifecycle('Saving a memory', stream=sys.stdout) as flow:
        _render_success(saved, json_mode=False, flow=flow)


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


def _installed(title: str) -> None:
    """The install code's screen once its work settled: the title the new version's screen continues."""
    import json

    from daecore import _handover

    working, done = _handover.install_rows({'mode': 'provision' if title.startswith('Setting up') else 'update'})
    screen = _handover.Screen()
    screen.title(title)
    screen.work(working)
    screen.done(done)
    term.continue_screen(json.dumps({'started': screen.started}))


def update():
    from daecore.cli.commands.update.receipt import UpdateReceipt, render_receipt

    # Show a pause that requires the operator to repair the shared index.
    paused = ('paused', {'detail': 'the index uses a different passage geometry',
                         'required_action': 'daecore refresh --all'})
    for disabled, rebuild in ((False, None), (True, None), (False, ('background', None)), (False, paused)):
        _installed(r'Updating from C:\Users\person\daecore')
        with term.lifecycle(r'Updating from C:\Users\person\daecore', stream=sys.stdout) as flow:
            show_installation_check(flow)
            term.step('info', 'Verifying installation', stream=sys.stdout)
            render_receipt(UpdateReceipt('0.3.0', '0.3.0', '2m 40s', host_rc=0, restarted=not disabled,
                                         ok=True, source_refresh=True, remains_disabled=disabled,
                                         index_rebuild=rebuild), flow=flow)
            flow.finish('complete', title='Updated')


def recovery():
    """A prepared installation fails its recall check and the previous installation is restored."""
    from daecore.cli.commands.update.receipt import render_activation_problem
    from daecore.daemon.update.progress import VERIFICATION_STAGE
    from daecore.daemon.update.proof import recall_failure

    _installed(r'Updating from C:\Users\person\daecore')
    with term.lifecycle(r'Updating from C:\Users\person\daecore', stream=sys.stdout) as flow:
        show_installation_check(flow)
        term.step('fail', VERIFICATION_STAGE,
                  detail=recall_failure({'error': {'message': 'service unavailable'}}), elapsed='12.4s')
        render_activation_problem(SimpleNamespace(status='failed-restored', notes=(), daemon_restarted=True),
                                  flow=flow, remains_disabled=False)


def failure():
    """A failure told once: the failing step with its path and fix, then the update's verdict.

    The model row comes from the real refusal wording and model observer.
    """
    from unittest import mock

    from daecore import paths
    from daecore.cli.commands.update.receipt import render_activation_problem
    from daecore.inference.model_preparation import RolePrepareOutcome
    from daecore.inference.model_progress import model_preparation_observer
    from daecore.private_files import ControlCustodyError, custody_refusal

    home = Path('C:/Users/person/.daecore')
    # A string path keeps one spelling on every platform.
    refusal = ControlCustodyError('control path has untrusted write access',
                                  'C:/Users/person/.daecore/models/managed', 'write')
    with mock.patch.object(paths, 'home', lambda: home), mock.patch.object(paths, 'models_home', lambda: home / 'models'):
        problem, remedy = custody_refusal(refusal)
    _installed(r'Updating from C:\Users\person\daecore')
    with term.lifecycle(r'Updating from C:\Users\person\daecore', stream=sys.stdout) as flow:
        show_installation_check(flow)
        observe = model_preparation_observer(SimpleNamespace(embedder_model='example'), rerun='daecore update')
        with observe('embedder', 'example') as report:
            report(RolePrepareOutcome('embedder', 'failed', problem, refusal.path, remedy))
        render_activation_problem(SimpleNamespace(status='failed-restored', notes=(), daemon_restarted=False),
                                  flow=flow, remains_disabled=True)


def refused():
    """A refusal before any change: the cause with its remedy, then an honest verdict."""
    from daecore.cli.commands.update.receipt import render_not_applied

    _installed(r'Updating from C:\Users\person\daecore')
    with term.lifecycle(r'Updating from C:\Users\person\daecore', stream=sys.stdout) as flow:
        show_installation_check(flow)
        render_not_applied(SimpleNamespace(
            notes=(), detail='Daecore could not be paused safely: it did not confirm the pause and is accepting work again',
            repair='daecore disable, then daecore update'), flow=flow)


def capacity():
    """Model pressure and uncertainty rendered by the shared production owner."""
    from daecore.artifact_cleanup import CapacityPreparation
    from daecore.inference.model_preparation import PlannedTransfer, PreparePlan
    from daecore.inference.model_progress import report_capacity_preparation

    transfer = PlannedTransfer('embedder', 'example/model', ('model.onnx',), 128 << 20, 128 << 20)
    before, after = PreparePlan((transfer,), 192 << 20), PreparePlan((transfer,), 512 << 20)
    report_capacity_preparation(CapacityPreparation(before, after, after.disk_sufficient, {
        'bytes_removed': 320 << 20, 'deferred': 1, 'errors': (),
    }), rerun='daecore update --models', stream=sys.stdout)
    unknown = PreparePlan((replace(transfer, download_bytes=None),), 512 << 20)
    report_capacity_preparation(CapacityPreparation(unknown, unknown, unknown.disk_sufficient),
                                rerun='daecore update --models', stream=sys.stdout)


def progress():
    """The shared loader and bar: transient inside a flow, one settled row outside."""
    with term.lifecycle(r'Adding C:\Users\person\atlas', stream=sys.stdout) as flow:
        flow.stage('apply', 'Indexing files', settled='Workspace files indexed')
        with term.task('Reading workspace files', stream=sys.stdout):
            pass
        with term.Progress('Indexing files', 2000, stream=sys.stdout) as bar:
            bar.update(2000)
        flow.finish('complete', title='Workspace ready', detail='2,000 files indexed')
    with term.task('Loading classifier', stream=sys.stdout):
        pass
    with term.Progress('Reclassifying memory', 4, stream=sys.stdout) as bar:
        bar.update(4)


def _setup_receipt(*, existing):
    from unittest.mock import patch

    from daecore.inference import profile
    from daecore.setup.bootstrap.receipt import render_completion
    from daecore.setup.bootstrap.types import InstallReadiness, InstallResult, StepResult

    result = InstallResult(0, steps=(StepResult('doctor', 'ok'),),
                           readiness=InstallReadiness('memory-ready', True, 0, 'Memory tools verified'))
    plan = SimpleNamespace(existing_setup=existing, setup_hosts=('example',), refresh=None)
    active = SimpleNamespace(profile=profile.profile_for_mode('cuda'))
    with patch.object(profile, 'active_profile', return_value=active):
        render_completion(plan, result, home=r'C:\Users\person\.daecore')


def setup():
    for existing in (False, True):
        _setup_receipt(existing=existing)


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
    with term.lifecycle(r'Updating from C:\Users\person\daecore', stream=sys.stdout) as flow:
        show_installation_check(flow)
        time.sleep(1.5)
        for label in ('Saving the previous index for recovery',
                      'Verifying hardware and preparing acceleration support',
                      'Preparing classifier — Checking files and running a model test'):
            term.step('info', label, stream=sys.stdout)
            time.sleep(2.5)
        with term.Progress('Rebuilding the search index', 400, stream=sys.stdout) as bar:
            for done in range(0, 401, 20):
                bar.update(done)
                time.sleep(0.15)
        flow.finish('complete', title='Updated')
    with term.task('Loading classifier', stream=sys.stdout):
        time.sleep(2)


def first_run():
    """`daecore setup` on a new machine: the install under setup's title, then setup's receipt
    once its full-screen pages close."""
    _installed(r'Setting up C:\Users\person\.daecore')
    _setup_receipt(existing=False)


def install_ends():
    """An install that fails under its title, one stopped with Ctrl-C, and a machine with no build."""
    from unittest import mock

    from daecore import _handover

    failed = _handover.Screen()
    failed.title('Updating to v0.3.1')
    failed.work('Installing')
    failed.failed('Could not install Daecore', 'package installation failed (exit 2)\n'
                  'error: Failed to fetch: https://pypi.org/simple/onnxruntime/')
    stopped = _handover.Screen()
    stopped.title('Updating to v0.3.1')
    stopped.work('Installing')
    stopped.cancelled('nothing changed')
    with mock.patch.object(_handover, 'this_platform', lambda: ('aarch64-pc-windows-msvc', 'Windows on Arm')):
        _handover.Screen().problem(*_handover.platform_refusal())


def not_set_up():
    """Before setup: the launcher's answers for a command, `setup --guide` and an agent host,
    then doctor's answer where setup was undone, all one sentence."""
    import _daecore_entry as launcher

    fresh = launcher.RuntimeSelection(None, False)
    for command, args in (('daecore', ['status']), ('daecore', ['setup', '--guide']), ('daecore-mcp', [])):
        launcher.answer_without_runtime(command, args, fresh)
    term.precondition(launcher.NOT_SET_UP, 'setup', stream=sys.stdout)


def version_notice():
    """The line before an interactive command: a newer Daecore command, then the daily notices
    for a newer release and for a newer commit in a source install's folder."""
    import argparse
    from unittest import mock

    from daecore.cli import version_notice as notice
    from daecore.daemon import release_notices

    newer = SimpleNamespace(seed_version='0.3.1', active_version='0.3.0')
    claims = (release_notices.ReleaseNotice('0.3.2', False, '0.3.1', 'daecore update'),
              release_notices.ReleaseNotice('1a2b3c4d5e6f7a8b', True, '0.3.0+src1f2e',
                                            r'daecore update --source C:\Users\person\daecore'))
    with mock.patch('daecore.daemon.runtime.detect_seed_drift', lambda: newer):
        notice.show(argparse.Namespace(cmd='status'))
    for claimed in claims:
        with mock.patch('daecore.daemon.runtime.detect_seed_drift', lambda: None), \
                mock.patch.object(release_notices, 'claim_human_release_notice', lambda claimed=claimed: claimed):
            notice.show(argparse.Namespace(cmd='status'))


def correct():
    """`daecore memory correct --replace`: the review, then the correction and how to undo it."""
    from daecore.approval import approve_binary, ask
    from daecore.cli.commands.memory.verbs import (
        _correction_question,
        _finish_correction,
        _show_corrected,
        _show_review,
    )

    current = SimpleNamespace(record=SimpleNamespace(id=_memory_id(1), is_current=True,
                                                     content='The nightly sync runs at 2 a.m.'))
    with term.lifecycle('Replacing a memory', stream=sys.stdout) as flow:
        _show_review([current], None, 'The nightly sync runs at 3 a.m.', 'the schedule moved')
        ask(flow, lambda: approve_binary(prompt=_correction_question('replace', [current], None), assume_yes=True,
                                         dry_run=False, stream=sys.stdout), step='Approve correction', stream=sys.stdout)
        detail = _show_corrected({'outcome': 'replaced', 'retired': [_memory_id(1)], 'id': _memory_id(2),
                                  'correction_id': 'corr_0a1b2c3d4e5f'}, replayed=False)
        _finish_correction(None, flow=flow, detail=detail)


def revert():
    """`daecore memory revert`: the restored memory, with the replacement the correction made removed."""
    from daecore.cli.commands.memory.verbs import _finish_revert, _show_reverted

    with term.lifecycle('Reverting correction corr_0a1b2c3d4e5f', stream=sys.stdout) as flow:
        detail = _show_reverted({'target_ids': [_memory_id(1)], 'removed_count': 1}, None)
        _finish_revert(flow, stream=sys.stdout, detail=detail)


def backup():
    """`daecore memory backup`: a checked snapshot of memory and settings."""
    from daecore.cli.commands.memory.backup import BackupOutcome, _finish_backup

    destination = Path(r'D:\backups\daecore')
    with term.lifecycle(f'Backing up to {destination}', stream=sys.stdout,
                        verdicts={'failed': 'Backup did not finish'}) as flow:
        flow.stage('resolved', 'Checking the backup folder', detail=str(destination))
        flow.stage('apply', 'Saving memory and settings', detail='encrypted; search indexes are left out')
        with term.task('Copying memory and settings', stream=sys.stdout) as task:
            task.stop('ok', detail='copied and checked')
        _finish_backup(BackupOutcome(ok=True, destination=destination, detail='', project_count=1,
                                     record_count=1204, meta_included=True), flow=flow)


def restore_plan():
    """`daecore memory restore <checkpoint>`: the plan approved before the question, here as its preview, for a
    checkpoint whose live store is damaged."""
    from daecore.cli.commands.memory.backup import _restore_review

    checkpoint = Path(r'C:\Users\person\.daecore\recovery\checkpoints\cp-20261020T150000000000Z-1a2b3c4d5e6f-m')
    plan = SimpleNamespace(path=checkpoint, created_at='2026-10-20T15:00:00Z', record_count=1204,
                           meta_included=True, destination_home=Path(r'C:\Users\person\.daecore'),
                           damaged_live_stores=[SimpleNamespace(
                               path=r'C:\Users\person\.daecore\projects\default\store.enc',
                               reason='its integrity check failed', erasure_floor_unknown=False)])
    with term.lifecycle(f'Previewing restore from {checkpoint}', stream=sys.stdout) as flow:
        term.review(*_restore_review(plan), stream=sys.stdout)
        flow.finish('complete', title='Preview only', detail='nothing was replaced')


def reclassify():
    """`daecore memory reclassify`: what --dry-run finds owed, then a run that labels it all."""
    from daecore.cli.commands.memory.reclassify import _show_labeled, _show_owed

    _show_owed(SimpleNamespace(memories=42, passages=1310, inputs=1290, retrying=0, due=1352))
    with term.Progress('Labeling memories and documents', 1352, stream=sys.stdout) as bar:
        bar.update(1352)
    _show_labeled(1290, SimpleNamespace(memories=0, passages=0, inputs=0, retrying=0, due=0), complete=True)


def rebuild_word_index():
    """`daecore memory rebuild-word-index`: a check that matches, one that finds drift, then the rebuild."""
    from daecore.cli.commands.memory.word_index import _finish

    drift = {'entry_faults': 3, 'text_error': None, 'rebuilt': False}
    for title, found in (('Checking the word index', {**drift, 'entry_faults': 0}),
                         ('Checking the word index', drift),
                         ('Rebuilding the word index', {**drift, 'rebuilt': True})):
        with term.lifecycle(title, stream=sys.stdout) as flow:
            _finish(found, flow=flow)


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


def _refreshed_workspaces(*, pause: float = 0.0) -> None:
    """The build's own display fed a fixture's events: a workspace that changed, one that did not, then
    memory search. ``pause`` slows each step so the live rows can be watched in a terminal."""
    import time

    from daecore.retrieval.build.workspace_progress import WorkspaceProgress, report_memory_search
    from daecore.retrieval.ledger_comparison import SweepResult

    def wait(scale=1.0):
        if pause:
            time.sleep(pause * scale)

    workspaces = ((r'C:\work\handbook', 'Handbook', 312, 32), (r'C:\work\research', 'Research', 1024, 0))
    folders = ('docs', 'docs/cli', 'docs/setup', 'notes')
    for position, (root, name, files, _changed) in enumerate(workspaces, 1):
        finding = WorkspaceProgress(name, position, len(workspaces), root, stream=sys.stdout)
        for index in range(files):
            finding.found(rf'{root}\{folders[index * len(folders) // files]}\{index}.md')
            wait(0.004)
        finding.close()
    for position, (root, name, files, changed) in enumerate(workspaces, 1):
        with WorkspaceProgress(name, position, len(workspaces), root, stream=sys.stdout) as watch:
            for index in range(1, files + 1):
                watch.compare(index, files, f'docs/{index}.md')
                wait(0.004)
            due = {f'docs/new-{index}.md': 'new' for index in range(3)}
            due.update({f'docs/{index}.md': 'changed' for index in range(changed - 4)})
            due['docs/retired.md'] = 'gone'
            if changed:
                watch.looked(SweepResult(due, {}, {}, True))
                watch.reads(len(due))
                for index, key in enumerate(due):
                    watch.turn(key)
                    wait(3 if index == 14 else 0.1)  # one slow file stays named while it runs
                    watch.turned(key, 'withdrawn' if key == 'docs/retired.md' else 'indexed')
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


def _restart_rows(flow, *, running: bool) -> None:
    """The rows `daecore restart` shows while it works, typed here because they wrap that work."""
    endpoint = '127.0.0.1:7424'
    flow.stage('resolved', 'Resolved the Daecore endpoint', detail=endpoint)
    flow.stage('preflight', 'Verifying Daecore ownership', detail='before termination')
    if running:
        flow.stage('apply', 'Draining and stopping Daecore', detail=endpoint)
        with term.task('Draining and stopping Daecore', stream=sys.stdout) as step:
            step.stop('ok')
    flow.stage('apply', 'Starting Daecore', detail=endpoint)
    with term.task('Starting Daecore', stream=sys.stdout) as step:
        step.stop('ok')


def restart():
    """`daecore restart` replacing a running Daecore."""
    from daecore.cli.commands.restart import _report_verified

    with term.lifecycle(None, stream=sys.stdout) as flow:
        _restart_rows(flow, running=True)
        _report_verified(flow, was_running=True, lingering_pid=None, finish=True)


def _disabled_state(status: str):
    from daecore.enablement import SentinelResult

    return [SentinelResult('user', Path(r'C:\Users\person\.daecore\disabled'), status)]


def enable():
    """`daecore enable` starting Daecore again, then `daecore enable atlas` for one workspace."""
    from daecore.cli.commands.lifecycle import (
        _run_lifecycle_transition,
        _show_workspace_availability,
    )
    from daecore.cli.commands.restart import _report_verified
    from daecore.daemon.disable import DaemonControlResult

    def started():
        with term.child_flow(stream=sys.stdout) as flow:
            _restart_rows(flow, running=False)
            _report_verified(flow, was_running=False, lingering_pid=None, finish=False)
        return DaemonControlResult('started', 'Daecore is running and verified')

    _run_lifecycle_transition(action='enable', sentinel_stage='Removing disabled state',
                              daemon_stage='Restarting Daecore', daemon_stage_detail='waiting for verified health',
                              transition=lambda: _disabled_state('removed'), daemon_control=started)
    _show_workspace_availability(disable=False, already=False, label='atlas', root=r'C:\Users\person\atlas',
                                 token='atlas', warning=None)


def disable():
    """`daecore disable` stopping Daecore, then `daecore disable atlas` for one workspace."""
    from daecore.cli.commands.lifecycle import (
        _run_lifecycle_transition,
        _show_workspace_availability,
    )
    from daecore.daemon.disable import DaemonControlResult

    _run_lifecycle_transition(action='disable', sentinel_stage='Creating disabled state',
                              daemon_stage='Stopping Daecore', daemon_stage_detail='waiting for shutdown',
                              transition=lambda: _disabled_state('created'),
                              daemon_control=lambda: DaemonControlResult('stopped', '127.0.0.1:7424 is down'))
    _show_workspace_availability(disable=True, already=False, label='atlas', root=r'C:\Users\person\atlas',
                                 token='atlas', warning=None)


_RELOCATE_FROM, _RELOCATE_TO = Path(r'C:\Users\person\.daecore'), Path(r'D:\Daecore')


def _relocate_plan():
    from daecore.daemon.relocation.coordinator import RelocatePlan
    from daecore.disk_capacity import CapacityAssessment, VolumeCapacity

    return RelocatePlan(source=_RELOCATE_FROM, target=_RELOCATE_TO, allowed=True,
                        reason='target is local-only and available', action_hint='daecore status',
                        capacity=CapacityAssessment(volumes=(VolumeCapacity(Path('D:\\'), 6_980_000_000,
                                                                            872_000_000_000),)),
                        payload_bytes=6_870_000_000)


def _renamed_plan():
    """A move on the drive the home is on, which renames the folder."""
    from daecore.daemon.relocation.coordinator import RelocatePlan
    from daecore.disk_capacity import CapacityAssessment, VolumeCapacity

    return RelocatePlan(source=_RELOCATE_FROM, target=Path(r'C:\Daecore'), allowed=True,
                        reason='target is local-only and available', action_hint='daecore status',
                        capacity=CapacityAssessment(volumes=(VolumeCapacity(Path('C:\\'), 1_048_576,
                                                                            212_000_000_000),)),
                        payload_bytes=6_870_000_000, method='rename')


def _relocated(service, *, old, connections=(), plan=None, rename_refused=None):
    """`daecore relocate D:\\Daecore --yes` whose move is recorded: the plan, then the four-part result."""
    from daecore.cli.commands.relocate import _approve, _finish, _render_plan
    from daecore.daemon.relocation.coordinator import RelocateResult

    plan = plan or _relocate_plan()
    # A refused rename is copied under a plan of its own.
    moved = plan if rename_refused is None else replace(plan, method='copy')
    with term.lifecycle(f'Moving Daecore to {plan.target}', stream=sys.stdout,
                        verdicts={'failed': 'Move did not finish'}) as flow:
        _render_plan(plan, stream=sys.stdout)
        _approve(plan, flow, assume_yes=True)
        with term.task("Moving Daecore's home", stream=sys.stdout) as task:
            task.stop('ok')
        _finish(RelocateResult(_RELOCATE_FROM, plan.target, moved=True, dry_run=False, activated=True,
                               service=service, plan=moved, detail='', rename_refused=rename_refused),
                connections=connections, connections_error=None,
                old=None if old is None else {'path': str(_RELOCATE_FROM), 'moved_to': str(plan.target),
                                              'payload_bytes': 6_870_000_000, 'more': False, **old},
                flow=flow)


def relocate():
    """A move to another drive: the service restarts and the old copy is already gone."""
    _relocated('running', old={'removed': True, 'waiting': None, 'left': []})


def relocate_waiting():
    """A move whose old copy waits on a file in use, with an agent app entry someone edited by hand."""
    _relocated('running', old={'removed': False, 'waiting': 'a file is open in another program', 'left': []},
               connections=(Path(r'C:\Users\person\.codex\config.toml'),))


def relocate_renamed():
    """`daecore relocate C:\\Daecore --yes` on the home's drive: the folder is renamed, so nothing is left behind."""
    _relocated('running', old=None, plan=_renamed_plan())


def relocate_rename_refused():
    """A rename refused because a program held a file in the home open: Daecore copied the home instead."""
    _relocated('running', old={'removed': False, 'waiting': None, 'left': []}, plan=_renamed_plan(),
               rename_refused='The process cannot access the file because it is being used by another process')


def relocate_restart_failed():
    """A recorded move whose service did not start at the new folder: the command fails and names the fix."""
    _relocated('failed', old={'removed': True, 'waiting': None, 'left': []})


def relocate_refused():
    """`daecore relocate E:\\Daecore` on a USB drive: refused before anything is copied."""
    from daecore.cli.commands.relocate import _refused

    plan = replace(_relocate_plan(), allowed=False, target=Path(r'E:\Daecore'),
                   reason='the target is not on a fixed local drive: E:\\ is a drive attached over USB',
                   action_hint='Choose a folder on a fixed local drive: Daecore stops working whenever its drive '
                               'is unplugged.')
    with term.lifecycle(f'Moving Daecore to {plan.target}', stream=sys.stdout,
                        verdicts={'failed': 'Move did not finish'}) as flow:
        _refused(plan, flow)


def relocate_preview():
    """`daecore relocate D:\\Daecore --dry-run`: the plan, and nothing moved."""
    from daecore.cli.commands.relocate import _preview

    with term.lifecycle(f'Moving Daecore to {_RELOCATE_TO}', stream=sys.stdout,
                        verdicts={'failed': 'Move did not finish'}) as flow:
        _preview(_relocate_plan(), flow)


def uninstall():
    """`daecore uninstall`, which keeps memory: what goes and what stays, its one question answered, then the
    receipt. Its notices are typed here from the removal step's wording."""
    from daecore.cli.commands import setup as command
    from daecore.setup.uninstall_types import UninstallNotice

    home = r'C:\Users\person\.daecore'
    files = [SimpleNamespace(target_path=Path(name), planned_status='removed', planned_detail='')
             for name in ('.claude.json', 'CLAUDE.md', 'config.toml', 'AGENTS.md')]
    notices = [('ok', 'Stop Daecore', 'Daecore stopped'),
               ('ok', 'Host wiring', '4 artifacts unwired'),
               ('ok', 'System removed', '9 paths — runtime, index, model caches, config/registry, backups'),
               ('ok', 'Memory bundle', rf'preserved — 1,204 records at {home}\projects'),
               ('ok', 'Keychain', 'preserved — bundle stays decryptable'),
               ('ok', 'Uninstall result', 'uninstalled')]
    with command._uninstall_flow(home, dry_run=False, purge=False) as flow:
        flow.stage('resolved', 'Planning the removal')
        flow.stage('preflight', 'Checking what is safe to remove')
        command._review_uninstall(files, purge=False, record_count=1204, key_plan=None, moves_left=())
        command._confirm_uninstall(flow, purge=False, home_path=home, assume_yes=False, confirm_purge=None,
                                   input_fn=_answer_yes)
        flow.stage('apply', 'Removing Daecore', detail='Daecore stays stopped until this finishes')
        for level, label, detail in notices:
            command._render_uninstall_notice(UninstallNotice(level, label, detail))
        command._render_uninstall_notice(UninstallNotice(
            'info', 'Memory kept', 'a later `daecore setup` adopts it; other workspaces were de-registered',
            persistent=True))
        command._render_uninstall_notice(UninstallNotice(
            'info', 'Daecore command', 'removed once this command exits; if it stays, run `pipx uninstall daecore`',
            persistent=True))
        flow.stage('verify', 'Checking nothing was left behind')
        flow.finish('complete', detail='only your encrypted memory remains in this folder once this command exits')


def help_all():
    """`daecore --help --all`: plain help plus the advanced commands and options."""
    parser = build_parser()
    parser.help_all = True
    parser.print_help()


def help_pages():
    """Each command's `--help` page, for every command some help lists; the root page has its own
    screens. A page that `--all` or an installed classifier changes follows in that form too."""
    import io

    from daecore.cli.parser.visibility import (
        _GROUP_VISIBILITY,
        VisibilityClass,
        listed_with_all_help,
    )

    def pages(parser, path=()):
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                for name, page in action.choices.items():
                    command = (*path, name)
                    if (_GROUP_VISIBILITY[path][name] is VisibilityClass.OPERATOR
                            or listed_with_all_help(' '.join(command))):
                        yield command, page
                    yield from pages(page, command)

    def rendered(page, show_all, stream=None):
        page.help_all = show_all
        page.print_help(file=stream)

    plain = dict(pages(build_parser(classifier_installed=False)))
    classified = dict(pages(build_parser(classifier_installed=True)))
    for command, page in plain.items():
        seen = set()
        for installed in (False, True):
            for show_all in (False, True):
                source = classified[command] if installed else page
                text = io.StringIO()
                rendered(source, show_all, text)
                if text.getvalue() in seen:
                    continue
                seen.add(text.getvalue())
                term.header(f'daecore {" ".join(command)} --help' + (' --all' if show_all else '')
                            + (' · with the classifier installed' if installed else ''))
                rendered(source, show_all)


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
           'refused': refused, 'capacity': capacity, 'progress': progress, 'setup': setup,
           'first-run': first_run, 'install-ends': install_ends, 'not-set-up': not_set_up,
           'version-notice': version_notice,
           # One screen for each command the screens above leave out.
           'remember': remember, 'correct': correct, 'revert': revert, 'backup': backup,
           'reclassify': reclassify, 'rebuild-word-index': rebuild_word_index,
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
