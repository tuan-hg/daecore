"""The still terminal pictures: example data for an invented installation, drawn by each command's own screen code."""
from __future__ import annotations

import io
import os
import re
import sys
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from itertools import groupby
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests._helpers.clock import fixed_clock  # noqa: E402
from tests.term.shape import strip_ansi  # noqa: E402

# One moment and one time zone for every screen, so that "12 min ago" and a date stay as drawn on every computer.
NOW = datetime(2026, 10, 24, 14, tzinfo=UTC)
# One version too, so that a release leaves the pictures as they are.
VERSION = '0.3.14'
MIB = 1 << 20
_ELAPSED = re.compile('\x1b\\[2m ·\\s+(?:[0-9]+m )?[0-9.]+s\x1b\\[[0-9;]*m')
# Anything but a colour or weight: a loader redrew its row, or a page took the whole screen.
_REDRAWN = re.compile('\r|\x1b\\[[0-9;?]*[^0-9;?m]')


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


def _painted(app, size) -> str:
    """What a full-screen program has drawn, in the terminal's own bold and dim."""
    from daecore import term

    cells, style = app.renderer.last_rendered_screen.data_buffer, app.renderer.style

    def weight(cell) -> tuple[str, ...]:
        attributes = style.get_attrs_for_style_str(cell.style)
        return tuple(name for name in ('bold', 'dim') if getattr(attributes, name))

    lines = []
    for row in range(size.rows):
        runs = groupby((cells[row][column] for column in range(size.columns)), key=weight)
        lines.append(''.join(term.style(''.join(cell.char for cell in run), *names, stream=sys.stdout)
                             for names, run in runs).rstrip())
    return '\n'.join(lines)


def _setup_page(show: Callable) -> None:
    """A page of setup's full-screen wizard, without the empty rows that a tall terminal leaves above its keys."""
    from prompt_toolkit import application
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output.vt100 import Vt100_Output

    from daecore.setup.bootstrap.wizard import InstallWizard

    size, drawn, real = Size(rows=60, columns=int(os.environ['COLUMNS'])), [], application.Application

    def keep(app) -> None:
        if not drawn:  # a page that closes is drawn again, empty
            drawn.append(_painted(app, size))

    def watched(**options):
        app = real(**options)
        app.after_render += keep
        return app

    with create_pipe_input() as keys, patch.object(application, 'Application', watched):
        keys.send_text('\r')
        show(InstallWizard(stream=sys.stdout, input=keys, output=Vt100_Output(io.StringIO(), lambda: size)))
    print(re.sub('\n{3,}', '\n\n', drawn[0]))


def _setup_device() -> None:
    from daecore import paths
    from daecore.inference import profile, system
    from daecore.setup.bootstrap import native_memory
    from daecore.setup.bootstrap.types import AcceleratorInstallPlan
    from daecore.setup.bootstrap.words import Downloads

    card = profile.HardwareSnapshot('win32', 'AMD64', True, 'NVIDIA GeForce RTX 3060 Ti', 'nvidia', None)
    cuda = AcceleratorInstallPlan('activate', profile_id=profile.profile_for_mode('cuda').profile_id, mode='cuda',
                                  label='CUDA', hardware=card, alternate_profile_id='cpu.r4')
    facts = ('System: Windows · x64', 'Processor: Intel Core i7-12700F · 12 cores', 'Memory: 15.8 GiB · 6.2 GiB free',
             'GPU: NVIDIA GeForce RTX 3060 Ti · 8 GiB')
    with (patch.object(system, 'system_details', lambda _hardware: facts),
          patch.object(paths, 'home', lambda: r'C:\Users\person\.daecore'),
          patch.object(paths, 'store_presence', lambda: ('absent', None))):
        notice = native_memory._detect_and_report_memory_store(quiet=True)
        _setup_page(lambda wizard: wizard.system(
            cuda, notice, downloads=Downloads(models=726 * MIB, gpu=872 * MIB, trial=True)))


def _setup_agents() -> None:
    from daecore.setup.detection import HostSignal
    from daecore.setup.hosts import HOST_KEYS

    _setup_page(lambda wizard: wizard.hosts({key: HostSignal(key, key in {'claude', 'codex'}) for key in HOST_KEYS}))


def _setup_ready() -> None:
    from tools.cli_gallery_installation import first_run

    with patch('daecore.__version__', VERSION):
        first_run()


def _update() -> None:
    from daecore import _handover
    from daecore.cli.commands.update.receipt import UpdateReceipt, render_receipt
    from daecore.daemon.release_notices import CHANGELOG_URL
    from daecore.daemon.update import progress
    from tools.cli_gallery_installation import updating

    steps = (progress.CHECK, progress.PAUSE, progress.SAVE, progress.PREPARE, progress.TEST, progress.RESTART)
    with updating(*steps, title=_handover.install_title({'mode': 'update'}, VERSION)) as flow:
        render_receipt(UpdateReceipt('0.3.13', VERSION, restarted=True, release_notes_url=CHANGELOG_URL), flow)


def _sources() -> None:
    from daecore.cli.commands.sources import render_sources
    from daecore.status.sources import _file_entry

    # A scanned PDF as the file ledger records it. The report finds the words and the fix.
    scan = _file_entry({'source_path': 'notes/scan.pdf', 'state': 'left_out', 'reason': 'unsupported',
                        'detail': 'no_text_layer', 'attempt_cause': None, 'pending': None, 'notes': None,
                        'partial': False, 'recovered': False, 'since': None, 'passage_count': None,
                        'needs_attention': True})
    connected = {'consent': 'consented', 'availability': 'available', 'lifecycle': 'current', 'enabled': 'enabled',
                 'repair': None, 'decisions': None, 'decisions_error': None}

    def workspace(name, files, passages, **more):
        return {**connected, 'source_id': name, 'kind': 'corpus', 'family': 'workspace', 'display_attribution': name,
                'searchable_files': files, 'indexed_count': passages, 'suggestions': {}, **more}

    def memory(family, name, count, **more):
        return {**connected, 'source_id': f'{family}:{name}', 'kind': 'native', 'family': family,
                'display_attribution': name, 'imported_count': count, **more}

    render_sources({'policy': {'automatic': True}, 'sections': {}, 'scope': {}, 'watcher': None, 'pending_unknown': False,
                    'complete': True, 'needs_action': True, 'sources': [
                        workspace('cedar', 781, 8701, decisions={'entries': [scan]}, suggestions={'copy': 2}),
                        workspace('handbook', 124, 986),
                        memory('claude', 'cedar', 200), memory('codex', 'Codex', 66),
                        memory('claude', 'Claude Code', None, consent='unconsented')]})


def _memory_export() -> None:
    from daecore.cli.commands.memory.transfer import FileScreen
    from daecore.transfer.contracts import ExportOutcome
    from daecore.transfer.export import ExportPreview
    from daecore.transfer.export_file import parse_code
    from tools.cli_gallery_memory import _answer_yes

    folder = PureWindowsPath('E:/')
    manifest = SimpleNamespace(counts={'records': 1248, 'preserved_records': 982, 'converted_native_records': 266,
                                       'combined_native_duplicates': 0})
    outcome = ExportOutcome(True, 'Export file saved', path=folder / f'daecore-memories-{NOW:%Y-%m-%d}.daecore',
                            total_bytes=3700 << 10)
    with FileScreen(stream=sys.stdout) as screen:
        screen.approve_export(ExportPreview(folder, manifest, 0, ('claude-code', 'codex')), input_fn=_answer_yes)
        screen.saved(parse_code('amber lantern copper museum velvet pebble'), outcome)
        screen.finish(outcome)


@dataclass(frozen=True)
class Still:
    """One picture. ``command`` is what a person typed, or ``None`` for a page that takes the whole screen. ``blocks``
    names the titled parts of the screen it shows; without them it shows all of it."""

    key: str
    page: str
    command: str | None
    alt: str
    show: Callable[[], None]
    blocks: tuple[str, ...] = ()

    def text(self, columns: int, stream) -> str:
        """The command and its screen as a terminal ``columns`` wide shows them, without elapsed times."""
        from daecore import resources, time_utils
        from daecore.resources import artifacts
        from daecore.term.live_row import LiveRow, Silent
        from daecore.term.wrapping import wrap_row

        quiet = LiveRow(stream, display=Silent())  # no loader, however long a slow computer takes
        with (patch.dict(os.environ, {'COLUMNS': str(columns), 'FORCE_COLOR': '1', 'NO_COLOR': ''}),
              patch.object(time_utils, '_machine_calendar', time_utils.UTC_CALENDAR),
              fixed_clock(NOW, resources, artifacts), redirect_stdout(stream), redirect_stderr(stream)):
            self.show()
        quiet.close()
        screen = _ELAPSED.sub('', stream.getvalue()).strip('\n')
        if _REDRAWN.search(screen):
            raise ValueError(f'{self.key}: the screen has more than its settled rows')
        # A command leaves some long rows to the terminal, which would continue an indented one at its left edge.
        rows = (wrap_row(row, columns, hang=re.match(' *', row)[0] + '  ') if row.startswith(' ') else row
                for row in screen.split('\n'))
        parts = '\n'.join(rows).split('\n\n')
        if self.blocks:
            shown = [part for part in parts if strip_ansi(part).split('\n')[0].split(' · ')[0] in self.blocks]
            if len(shown) != len(self.blocks):
                raise LookupError(f'{self.key}: the screen has {len(shown)} of the blocks {self.blocks}')
            parts = shown
        prompt = [f'\x1b[2m$ \x1b[0m{self.command}'] if self.command else []
        return '\n\n'.join([*prompt, *parts])


STILLS = (
    Still('setup-device', 'docs/quickstart.md', None,
          'The first page of setup lists the system, processor, memory and GPU that it found. Beneath, it says how Daecore '
          'will run: searches on the NVIDIA GPU or the CPU, whichever proves faster, its folder, and a download of about '
          '1.6 GiB.', _setup_device),
    Still('setup-agents', 'docs/quickstart.md', None,
          'The second page of setup lists the supported agents. Claude Code and Codex come first and are selected, each '
          'with the note Settings found. The others follow, not selected, each with the note No settings found.',
          _setup_agents),
    Still('setup-ready', 'docs/quickstart.md', 'daecore setup',
          'daecore setup has finished. Its rows say that the models are ready, the agents are connected, search uses the '
          'NVIDIA GPU and everything is checked. Then come the logo with the version, Ready on this device, and two next '
          'steps: open a new agent session and add a first workspace.', _setup_ready),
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
    Still('sources', 'docs/project-documents.md', 'daecore sources',
          'daecore sources lists the workspaces cedar and handbook with their searchable files and passages. In cedar, '
          'notes/scan.pdf was left out because it has no text layer, and the row beneath it gives the fix. The connected '
          'Claude Code and Codex memory follows.', _sources),
    Still('update', 'docs/install.md', 'daecore update',
          'daecore update has finished. Its rows run from Installed to Daecore restarted. Then come the logo with the '
          'change from v0.3.13 to v0.3.14, Updated, and a link to the release notes.', _update),
    Still('memory-export', 'docs/moving.md', 'daecore memory export E:/',
          'daecore memory export counts 1,248 memories and asks before it saves them. Then it names the encrypted file on '
          'drive E and shows a six-word code, which it shows only once.', _memory_export),
)
