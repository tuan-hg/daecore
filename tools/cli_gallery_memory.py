"""The gallery's screens for saved memory, rendered from fixtures like the rest of ``cli_gallery``."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

from daecore import term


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
        screen.progress('Checking the saved memories', None)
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
    """`daecore memory backup`: a checked snapshot of memory and health records."""
    from daecore.cli.commands.memory.backup import BackupOutcome, _finish_backup

    destination = Path(r'D:\backups\daecore')
    with term.lifecycle(f'Backing up to {destination}', stream=sys.stdout,
                        verdicts={'failed': 'Backup did not finish'}) as flow:
        flow.stage('resolved', 'Checking the backup folder', detail=str(destination))
        flow.stage('apply', 'Saving memory and health records', detail='encrypted; search indexes are left out')
        with term.task('Copying memory and health records', stream=sys.stdout) as task:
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


def rebuild_word_index():
    """`daecore memory rebuild-word-index`: a check that matches, one that finds drift, then the rebuild."""
    from daecore.cli.commands.memory.word_index import _finish

    drift = {'entry_faults': 3, 'text_error': None, 'rebuilt': False}
    for title, found in (('Checking the word index', {**drift, 'entry_faults': 0}),
                         ('Checking the word index', drift),
                         ('Rebuilding the word index', {**drift, 'rebuilt': True})):
        with term.lifecycle(title, stream=sys.stdout) as flow:
            _finish(found, flow=flow)
