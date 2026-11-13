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


def _search_response():
    return SimpleNamespace(
        items=[{'reference': 'mem_' + 'a' * 64, 'rank': 1, 'kind': 'owned_memory',
                'usefulness_probability': .92, 'recorded_at': '2026-10-20T15:04:00Z', 'time_basis': 'recorded',
                'excerpt': 'Verify the changed behavior before committing. Keep failure and recovery evidence together.'},
               {'reference': 'corp_' + 'b' * 64, 'rank': 2, 'kind': 'corpus',
                'usefulness_probability': .86, 'recorded_at': '2026-10-18', 'time_basis': 'dated_in_document',
                'source_path': 'docs/release.md',
                'section_path': 'Verification', 'excerpt': 'A passing check proves only the behavior it exercises.'}],
        pending=[], selection={'status': 'confident'}, notices=[],
    )


def search():
    from daecore.cli.commands.retrieval.search import _render_search

    _render_search(_search_response(), verbose=False)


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
                     'decisions': {'summary': {'parser_files': 124, 'emitted_chunks': 986, 'flagged_files': 3},
                                   'entries': [{'entry_kind': 'parser', 'source_path': 'notes/scan.pdf',
                                                'verdict': None, 'stage': None, 'reason': 'no_extractable_text',
                                                'parser_disposition': 'unsupported', 'flagged': False,
                                                'chunk_count': None, 'margin': None, 'needs_attention': True}],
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
    memory['saved']['retained'] = 982
    memory['saved']['active'] = 800
    memory['saved']['dormant'] = 182
    memory['saved']['long_term'] = 24
    memory['saved']['short_term'] = 958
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
    memory = {'service': {'processes': 1, 'private_bytes': 341 << 20, 'peak_bytes': 1024 << 20},
              'workers': {'processes': 2, 'private_bytes': 60 << 20, 'peak_bytes': 1229 << 20},
              'connections': {'processes': 3, 'private_bytes': 58 << 20, 'peak_bytes': 126 << 20},
              'gpu': {'used_bytes': 1843 << 20, 'total_bytes': 8 << 30}, 'committed_bytes': 6 << 30}
    # The workspace this folder belongs to, as the Service panel names it, beside the fixture home.
    workspaces = [{'workspace_id': snapshot.workspace.workspace_id, 'name': snapshot.workspace.name,
                   'root': str(DISPLAY_HOME.parent.parent / 'work' / 'repo'), 'disabled': False,
                   'availability': 'available'}]
    corpus = {'generation': 7, 'chunks': 986, 'files': 124, 'workspaces': [
        {'workspace_id': snapshot.workspace.workspace_id, 'files': 124, 'chunks': 986}]}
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
    from daecore.doctor.render import TITLE, render_human
    from tests._helpers.doctor import doctor_result

    checks = tuple(check for area in doctor_result().areas for check in area.checks)
    seconds = {check.check_id: 0.4 for check in checks}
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
            render_human(result, flow=flow, stream=sys.stdout, seconds=seconds, verbose=verbose)


def memory_health():
    from daecore.cli.commands.memory.health import render_memory_health
    from tests._helpers.evidence_ids import mem_ref

    flagged = [{'id': mem_ref(f'flagged-{index}'), 'status': status, 'opening': opening}
               for index, (status, opening) in enumerate((
                   ('gone', 'The retry budget for writes is three…'),
                   ('changed', 'Recall reads the published index…'),
                   ('changed', 'Workspaces are added explicitly; setup…'),
                   ('changed', 'Backups are encrypted with the store key')))]
    render_memory_health({
        'observed_at': '2026-10-24T09:00:00-05:00',
        'code_references': {'state': 'available', 'flagged_memories': 0, 'recently_missing': 0, 'unchecked': 0, 'not_tracked': 0},
        'citations': {'state': 'available', 'memories': flagged,
                      'counts': {'needs_rechecking': 5, 'gone': 1, 'changed': 4, 'unresolved': 0, 'moved': 0, 'pending': 0,
                                 'current': 40, 'checked': 45}},
        'composition': {'state': 'available',
                        'saved': {'current': 982, 'long_term': 24, 'short_term': 958, 'active': 800, 'dormant': 182},
                        'imported': 266, 'providers': [{'name': 'Claude Code', 'count': 200},
                                                       {'name': 'Codex', 'count': 66}],
                        'usable': 1248, 'cited': 64},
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


def preview():
    from daecore.cli.commands.remove import _render_plan

    # A string path keeps one spelling on every platform.
    with term.lifecycle('Previewing removal of Atlas', stream=sys.stdout) as flow:
        _render_plan(SimpleNamespace(entry=SimpleNamespace(root_path=r'C:\work\Atlas', availability='active'),
                                    inventory=SimpleNamespace(chunk_count=986, documents=range(124))), 'Atlas',
                     stream=sys.stdout)
        flow.finish('complete', title='Preview only', detail='nothing removed')


def forget():
    """Scheduling permanent erasure: the impact being approved, the approval, then the receipt."""
    from datetime import UTC, datetime

    from daecore.cli.commands.forget import _emit_schedule_receipt, _render_impact
    from daecore.time_utils import calendar

    ids = tuple(f'mem_{index}{"0a1b2c3d" * 8}'[:68] for index in range(3))
    plan = SimpleNamespace(record_count=3, scope={'kind': 'record', 'reference': ids[0]}, direct_match_count=1,
                           historical_count=2, shared_origin_count=0, record_ids=ids, quarantined_count=0,
                           unattributable_held_count=0)
    with term.lifecycle('Scheduling permanent erasure', stream=sys.stdout) as flow:
        _render_impact(plan)
        flow.stage('approval', 'Approval', detail='typed confirmation')
        flow.approval_granted(detail='typed confirmation matched')
        _emit_schedule_receipt(SimpleNamespace(request_id='fr_0a1b2c3d4e5f', record_count=3,
                                               execute_after=datetime(2026, 10, 21, 17, tzinfo=UTC)),
                               json_mode=False, show=calendar().show)
        flow.finish('complete', title='Erasure scheduled')


def sync():
    """A catch-up with a source it could not fully read and one not yet connected, then a saved memory."""
    from unittest import mock

    from daecore.cli.commands import sync as sync_command
    from daecore.cli.commands.memory.remember import _render_success
    from daecore.cli.commands.sync import _emit_result
    from daecore.memory.records.remember import RememberDisposition
    from daecore.sync.result import LaneResult, SyncResult
    from daecore.workspace import registry as workspace_registry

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
        _emit_result(SyncResult(mode='manual', ok=False, exit_code=4, lanes=lanes,
                                summary='1 source could not be fully synced'),
                     json_mode=False, flow=flow)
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
    term.typed_confirm('Confirm permanent erasure', expected='FORGET', input_fn=lambda: 'cancel')
    term.block('cancel')
    term.header('Host checklist (static preview)')
    for selected, name, detail in [(True, 'Codex', 'Detected'), (False, 'Cursor', 'Available')]:
        title = checklist_title(name, 'user', detail, name_width=8, meta_width=5)
        mark = term.glyph('●' if selected else '○')
        term.paragraph(mark + ' ' + ''.join(text for _role, text in title), indent=2)
    term.block(help_text(CHECKLIST_INSTRUCTION, stream=sys.stdout, indent=2))


def lifecycle():
    with term.lifecycle(r'Adding C:\Users\person\atlas', stream=sys.stdout) as flow:
        flow.stage('resolved', 'Workspace resolved', detail='Atlas')
        flow.stage('approval', 'Approve workspace intake')
        flow.approval_granted(detail='Fixture approval; no files are changed')
        flow.stage('apply', 'Indexing files', settled='Workspace files indexed')
        flow.finish('complete', title='Workspace ready', detail='986 file chunks indexed')


def _installed(title: str) -> None:
    """The install code's screen once its work settled: the title the new version's screen continues."""
    import json

    from daecore import _handover

    screen = _handover.Screen()
    screen.title(title)
    screen.work('Installing')
    screen.done('Installed')
    term.continue_screen(json.dumps({'started': screen.started}))


def update():
    from daecore.cli.update_receipt import UpdateReceipt, render_receipt

    # Online, disabled, online with the index rebuild a new policy needs, and
    # that rebuild held by a durable pause.
    from daecore.server.config_observer import _REQUIRED_ACTION_REBUILD_FAILED

    paused = ('paused', {'detail': 'rebuilding the index after a settings change failed 3 times',
                         'required_action': _REQUIRED_ACTION_REBUILD_FAILED})
    for disabled, rebuild in ((False, None), (True, None), (False, ('background', None)), (False, paused)):
        _installed(r'Updating from C:\Users\person\daecore')
        with term.lifecycle(r'Updating from C:\Users\person\daecore', stream=sys.stdout) as flow:
            flow.stage('preflight', 'Checking the new version', settled='New version verified')
            term.step('info', 'Verifying installation', stream=sys.stdout)
            render_receipt(UpdateReceipt('0.3.0', '0.3.0', '2m 40s', host_rc=0, restarted=not disabled,
                                         ok=True, source_refresh=True, remains_disabled=disabled,
                                         index_rebuild=rebuild), flow=flow)
            flow.finish('complete', title='Updated')


def recovery():
    """A new version that failed its check: the worker's failing stage, then the restored verdict."""
    from daecore.cli.update_receipt import render_activation_problem

    _installed(r'Updating from C:\Users\person\daecore')
    with term.lifecycle(r'Updating from C:\Users\person\daecore', stream=sys.stdout) as flow:
        flow.stage('preflight', 'Checking the new version', settled='New version verified')
        term.step('fail', 'Verifying the new version, models and stored data',
                  detail='the new version did not answer its health check', elapsed='12.4s')
        render_activation_problem(SimpleNamespace(status='failed-restored', notes=(), daemon_restarted=True),
                                  flow=flow, remains_disabled=False)


def failure():
    """A failure told once: the failing step with its path and fix, then the update's verdict.

    The model row comes from the real refusal wording and model observer.
    """
    from unittest import mock

    from daecore import paths
    from daecore.cli.update_receipt import render_activation_problem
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
        flow.stage('preflight', 'Checking the new version', settled='New version verified')
        observe = model_preparation_observer(SimpleNamespace(embedder_model='example'), rerun='daecore update')
        with observe('embedder', 'example') as report:
            report(RolePrepareOutcome('embedder', 'failed', problem, refusal.path, remedy))
        render_activation_problem(SimpleNamespace(status='failed-restored', notes=(), daemon_restarted=False),
                                  flow=flow, remains_disabled=True)


def refused():
    """A refusal before any change: the cause with its remedy, then an honest verdict."""
    from daecore.cli.update_receipt import render_not_applied

    _installed(r'Updating from C:\Users\person\daecore')
    with term.lifecycle(r'Updating from C:\Users\person\daecore', stream=sys.stdout) as flow:
        flow.stage('preflight', 'Checking the new version', settled='New version verified')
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


def setup():
    from daecore.setup.bootstrap.receipt import render_completion
    from daecore.setup.bootstrap.types import InstallReadiness, InstallResult, StepResult

    result = InstallResult(0, steps=(StepResult('doctor', 'ok'),),
                           readiness=InstallReadiness('memory-ready', True, 0, 'Memory tools verified'))
    for existing in (False, True):
        plan = SimpleNamespace(existing_setup=existing, accelerator=SimpleNamespace(label='CUDA profile'),
                               native_memory=SimpleNamespace(selected=()), setup_hosts=('example',), refresh=None)
        render_completion(plan, result, home=r'C:\Users\person\.daecore')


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
        flow.stage('preflight', 'Checking the new version', settled='New version verified')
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
    from daecore.setup.bootstrap.receipt import render_completion
    from daecore.setup.bootstrap.types import InstallReadiness, InstallResult, StepResult

    _installed(r'Setting up C:\Users\person\.daecore')
    result = InstallResult(0, steps=(StepResult('doctor', 'ok'),),
                           readiness=InstallReadiness('memory-ready', True, 0, 'Memory tools verified'))
    plan = SimpleNamespace(existing_setup=False, accelerator=SimpleNamespace(label='CUDA profile'),
                           native_memory=SimpleNamespace(selected=()), setup_hosts=('example',), refresh=None)
    render_completion(plan, result, home=r'C:\Users\person\.daecore')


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


def help_all():
    """`daecore --help --all`: plain help plus the advanced commands and options."""
    parser = build_parser()
    parser.help_all = True
    parser.print_help()


SCREENS = {'front': render_front_door,
           'help': lambda: build_parser().print_help(), 'help-all': help_all, 'search': search,
           'search-start': search_start, 'cancelled': cancelled,
           'sources': sources, 'status': status, 'status-verbose': lambda: status(verbose=True),
           'doctor': doctor, 'doctor-verbose': lambda: doctor(verbose=True), 'memory-health': memory_health,
           'restore': restore,
           'preview': preview, 'forget': forget, 'sync': sync, 'errors': errors, 'prompts': prompts,
           'lifecycle': lifecycle, 'update': update, 'recovery': recovery, 'failure': failure,
           'refused': refused, 'capacity': capacity, 'progress': progress, 'setup': setup,
           'first-run': first_run, 'install-ends': install_ends, 'not-set-up': not_set_up,
           'version-notice': version_notice}
# Timed demonstrations: never part of 'all' or the snapshot set.
DEMOS = {'live': live}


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
