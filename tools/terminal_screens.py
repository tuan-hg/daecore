"""The still terminal pictures: example data for an invented installation, drawn by each command's own screen code."""
from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.term.shape import strip_ansi  # noqa: E402

# One moment and one time zone for every screen, so that "12 min ago" and a date stay as drawn on every computer.
NOW = datetime(2026, 10, 24, 14, tzinfo=UTC)
MIB = 1 << 20
_ELAPSED = re.compile('\x1b\\[2m · [0-9.]+s\x1b\\[[0-9;]*m')


def _status() -> None:
    from daecore.artifact_observation import ArtifactObservation
    from daecore.cli.commands.status.screen import render_status
    from tests._helpers.status import status_snapshot

    base = status_snapshot()
    gpu, now = {'provider': 'CUDAExecutionProvider'}, NOW.timestamp()
    ram = {'total': {'processes': 6, 'measured_processes': 6, 'enumerated': True, 'private_bytes': 459 * MIB,
                     'measured_bytes': 459 * MIB},
           'service': {'processes': 1, 'private_bytes': 341 * MIB, 'peak_bytes': 1024 * MIB},
           'workers': {'processes': 2, 'private_bytes': 110 * MIB, 'peak_bytes': 1229 * MIB},
           'connections': {'processes': 3, 'private_bytes': 8 * MIB, 'peak_bytes': 24 * MIB},
           'gpu': {'used_bytes': 1024 * MIB, 'total_bytes': 8192 * MIB}, 'committed_bytes': 6 << 30}
    counts = (('cedar', 781, 8701), ('handbook', 124, 986))
    saved, claude, codex = 982, 200, 66
    memory = {**base.inventory['memory']['data'], 'saved': {'current': saved, 'retained': saved},
              'imported': {'usable': claude + codex, 'retained': claude + codex}, 'usable': saved + claude + codex,
              'providers': {'claude': {'name': 'Claude Code', 'usable': claude, 'retained': claude},
                            'codex': {'name': 'Codex', 'usable': codex, 'retained': codex}}}
    corpus = {'generation': 7, 'files': sum(files for _, files, _ in counts), 'chunks': sum(n for *_, n in counts),
              'workspaces': [{'workspace_id': name, 'files': files, 'chunks': passages, 'flagged_files': 0,
                              'state_counts': {'indexed': files, 'out_of_date': 0, 'not_indexed_yet': 0, 'left_out': 0}}
                             for name, files, passages in counts]}
    outcomes = {kind: {'outcome': 'succeeded', 'recorded_at': datetime(2026, 10, day, hour, minute, tzinfo=UTC).isoformat()}
                for kind, day, hour, minute in (('daecore.cli.update', 22, 9, 50), ('daecore.cli.store.backup', 18, 11, 35))}
    backup = ArtifactObservation(
        str(ROOT), 'checkpoints', 'backup', 'managed_backup', 'example', 'current format', 'newest backup', 'none',
        compatibility='supported', created_at=datetime(2026, 10, 24, 5, tzinfo=UTC).isoformat())
    render_status(replace(
        base, version=None,
        operations={'recent': [], 'gaps': False, 'active': None, 'last': outcomes},
        workspaces=[{'workspace_id': name, 'name': name, 'root': f'C:/projects/{name}', 'disabled': False,
                     'availability': 'available'} for name, *_ in counts],
        tool_usage={'state': 'available', 'observed_at': now, 'started_at': now - 9e6, 'coverage': '',
                    'recent': {'calls': 145, 'tools': 8, 'complete_window': True, 'errors': 0, 'recall_ms': None,
                               'last_call': {'at': now - 120, 'tool': 'recall'}}},
        inventory={'memory': {**base.inventory['memory'], 'data': memory},
                   'corpus': {**base.inventory['corpus'], 'data': corpus}},
        resources={'disk': {'state': 'available', 'unique_file_bytes': 7885 * MIB,
                            'observed_at': (NOW - timedelta(minutes=12)).isoformat()},
                   'artifacts': {'state': 'available', 'observed_at': NOW.isoformat(), 'issues': [],
                                 'items': [backup.as_dict()]}},
        daemon=replace(base.daemon, device='NVIDIA GeForce RTX 3060 Ti', process_memory=ram,
                       execution_profile={'mode': 'cuda', 'roles': dict.fromkeys(
                           ('corpus_embedding', 'query_embedding', 'reranking'), gpu)},
                       attachments={'attachments': {'conversation': 2, 'operation': 0}}),
        models=replace(base.models, posture='ready', roles=tuple(
            {'role': role, 'model_id': role, 'state': 'ready'} for role in ('embedder', 'reranker')))))


def _memory_health() -> None:
    from daecore.cli.commands.memory.health import render_memory_health

    def counted(*rows):
        return {'state': 'available', 'unknown': 0, 'counts': [{'name': name, 'count': count} for name, count in rows]}

    ages = ((0, 7, 120), (7, 30, 310), (30, 90, 412), (90, None, 140))
    render_memory_health({
        'observed_at': NOW.isoformat(),
        'code_references': {'state': 'available', 'flagged_memories': 0, 'recently_missing': 0, 'unchecked': 0,
                            'not_tracked': 0},
        'citations': {'state': 'available', 'memories': [], 'counts': {
            'needs_rechecking': 0, 'gone': 0, 'changed': 0, 'unresolved': 0, 'moved': 0, 'pending': 0, 'current': 412,
            'checked': 412}},
        'composition': {'state': 'available', 'saved': {'current': 982}, 'imported': 266, 'usable': 1248, 'cited': 412,
                        'providers': [{'name': 'Claude Code', 'count': 200}, {'name': 'Codex', 'count': 66}]},
        'recall_returns': {'state': 'available', 'returned_in_last_30_days': 384,
                           'shared': {'returned_to_another_app': 138, 'saved_and_returned_to_agent_apps': 320}},
        'age': {'state': 'available', 'buckets': [{'from_days': first, 'to_days': last, 'count': count}
                                                  for first, last, count in ages]},
        'clients': counted(('claude-code', 591), ('codex-mcp-client', 318), ('operator', 73)),
        'models': counted(('Claude Opus 5.6', 604), ('gpt-6-astra', 378)),
        'changes': {'state': 'available', 'days': 7,
                    'actions': {'created': 120, 'corrected': 31, 'cited': 22, 'annotated': 18}},
    })


def _search() -> None:
    from daecore.cli.commands.retrieval.search import _render_search

    _render_search(SimpleNamespace(
        items=[{'reference': 'mem_70c2d9e4' + 'a' * 56, 'rank': 1, 'kind': 'owned_memory', 'usefulness_probability': .94,
                'recorded_at': datetime(2026, 10, 20, 15, 4, tzinfo=UTC).isoformat(), 'time_basis': 'recorded',
                'excerpt': 'Cedar builds previews in a temporary directory to protect the live site.'},
               {'reference': 'corp_4be19c07' + 'b' * 56, 'rank': 2, 'kind': 'corpus', 'usefulness_probability': .88,
                'recorded_at': '2026-10-18', 'time_basis': 'dated_in_document', 'source_path': 'docs/previews.md',
                'section_path': 'Previews > Where a preview is built',
                'excerpt': 'Each preview gets a temporary directory of its own. A failed build is thrown away with it, '
                           'so the help pages that visitors read never change until a build has passed.'}],
        selection={'status': 'confident'}, notices=[], ranking={'reranker_state': 'served'}), verbose=False)


def _doctor() -> None:
    from daecore import term
    from daecore.doctor.contracts import DoctorVerdict
    from daecore.doctor.findings import action_for_reason
    from daecore.doctor.progress import DoctorTimes
    from daecore.doctor.render import TITLE, render_human
    from tests._helpers.doctor import doctor_result

    reason = 'recovery_checkpoint_missing'
    checks = tuple(replace(check, verdict=DoctorVerdict.FAILED, reason_code=reason, action=action_for_reason(reason),
                           counts={'verified_checkpoints': 0, 'failed_attempts': 0})
                   if check.check_id == 'recovery.checkpoints.health' else check
                   for area in doctor_result().areas for check in area.checks)
    with term.lifecycle(TITLE, stream=sys.stdout) as flow:
        render_human(doctor_result(checks=checks), flow=flow, stream=sys.stdout, times=DoctorTimes(), verbose=False)


@dataclass(frozen=True)
class Still:
    """One picture. ``blocks`` names the titled parts of the screen it shows; without them it shows all of it."""

    key: str
    page: str
    command: str
    alt: str
    show: Callable[[], None]
    blocks: tuple[str, ...] = ()

    def text(self, columns: int, stream) -> str:
        """The command and its screen as a terminal ``columns`` wide shows them, without elapsed times."""
        from daecore import resources, time_utils
        from daecore.resources import artifacts

        with (patch.dict(os.environ, {'COLUMNS': str(columns), 'FORCE_COLOR': '1', 'NO_COLOR': ''}),
              patch.object(time_utils, '_machine_calendar', time_utils.UTC_CALENDAR),
              patch.object(time_utils, 'utc_now', lambda: NOW), patch.object(resources, 'utc_now', lambda: NOW),
              patch.object(artifacts, 'utc_now', lambda: NOW), redirect_stdout(stream), redirect_stderr(stream)):
            self.show()
        parts = _ELAPSED.sub('', stream.getvalue()).strip('\n').split('\n\n')
        if self.blocks:
            shown = [part for part in parts if strip_ansi(part).split('\n')[0].split(' · ')[0] in self.blocks]
            if len(shown) != len(self.blocks):
                raise LookupError(f'{self.key}: the screen has {len(shown)} of the blocks {self.blocks}')
            parts = shown
        return f'\x1b[2m$ \x1b[0m{self.command}\n\n' + '\n\n'.join(parts)


STILLS = (
    Still('search', 'docs/usage.md', 'daecore search "Why do Cedar previews use a temporary directory?"',
          'daecore search answers with two results. The saved memory comes first, then a passage from docs/previews.md. '
          'Each shows its text, a short ID, its estimated usefulness and its date.', _search),
    Still('status', 'docs/usage.md', 'daecore status',
          'daecore status shows that Daecore is online, its last update and backups, and the RAM, GPU memory and disk '
          'space it uses. Then it shows two connected agent sessions, 982 saved memories, 266 agent memories and two '
          'workspaces with their searchable files and passages.', _status,
          ('Installation', 'Resources', 'Agents', 'Memory', 'Workspaces')),
    Still('memory-health', 'docs/usage.md', 'daecore memory health',
          'daecore memory health shows what 982 saved memories are made of: how many cite a source and return in recall, '
          'and bars for their age, the app that saved them and the model that wrote them.', _memory_health,
          ('Composition', 'Age of saved memories', 'Saved from', 'Written by')),
    Still('doctor', 'docs/troubleshooting.md', 'daecore doctor',
          'daecore doctor lists nine areas. Eight pass. Backups & recovery failed because no verified backup exists, and '
          'the row beneath it gives the fix.', _doctor),
)
