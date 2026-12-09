"""Public argument, prompt and machine-result contracts for moving memories between devices."""
import json
import os
import sys
from contextlib import contextmanager
from io import StringIO
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.cli.commands.memory import transfer
from daecore.cli.parser.builder import build_parser
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import (
    WHILE_DISABLED_POLICY,
    cli_entrypoint_path,
    descriptor_for,
    operation_type_for_cli,
)
from daecore.transfer.contracts import ExportOutcome, ImportOutcome
from daecore.transfer.export_file import ExportCode
from tests.term.shape import terminal_screen


@pytest.fixture
def terminal(monkeypatch, capsys):
    class Console:
        def __init__(self, stream, fd):
            self.stream, self.fd = stream, fd

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def isatty(self):
            return True

        def fileno(self):
            return self.fd

    @contextmanager
    def attached(answers='y\n'):
        with open(os.devnull, 'rb') as device:
            if os.name == 'nt':
                import ctypes

                monkeypatch.setattr(ctypes.windll.kernel32, 'GetConsoleMode', lambda *_: 1)
            for name in ('stdin', 'stdout', 'stderr'):
                stream = StringIO(answers) if name == 'stdin' else getattr(sys, name)
                monkeypatch.setattr(sys, name, Console(stream, device.fileno()))
            yield
    return attached


def test_disabled_export_saves_the_file_without_starting_a_service(tmp_path, monkeypatch, capsys, terminal):
    from functools import partial

    from daecore.cli import main
    from daecore.relay_support import startup
    from daecore.transfer.export_file import KdfCost
    from tests.transfer._harness import TransferHomes

    homes = TransferHomes(tmp_path)
    homes.seed_source(imported=False, owned=1)
    before = homes.read_store(homes.source, homes.source_user)
    (homes.source / 'disabled').write_text('{}', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(startup, 'spawn_daemon_process', lambda *a, **k: pytest.fail('export started a service'))
    monkeypatch.setattr(transfer, 'export_memories', partial(transfer.export_memories, kdf_cost=KdfCost(64, 1, 1)))
    monkeypatch.setattr(sys, 'argv', ['daecore', 'memory', 'export', str(homes.exchange), '--json'])
    with homes.as_source(), terminal(), pytest.raises(SystemExit) as exit_status:
        main()

    streams = capsys.readouterr()
    assert exit_status.value.code == exit_codes.OK, streams
    result = json.loads(streams.out)
    assert result['ok'] and result['offered_counts']['records'] == 1
    exported, = homes.exchange.glob('*.daecore')
    assert exported.stat().st_size == result['total_bytes']
    assert 'Code: ' in streams.err
    assert (homes.source / 'disabled').is_file()
    assert homes.read_store(homes.source, homes.source_user) == before


@pytest.mark.parametrize('answer,approved', [('Y', True), ('YeS', True), ('', False), (None, False), ('interrupt', False)])
def test_only_an_explicit_yes_ends_the_undo_window(answer, approved):
    screen_stream = StringIO()
    request = SimpleNamespace(status='pending', execute_after='2026-11-14T09:00:00Z',
                              record_count=2, scope={'kind': 'workspace', 'workspace_label': 'Atlas'})

    def respond():
        if answer is None:
            raise EOFError
        if answer == 'interrupt':
            raise KeyboardInterrupt
        return answer

    with transfer.FileScreen(stream=screen_stream) as screen:
        assert screen.approve_forget(request, input_fn=respond) is approved
    shown = screen_stream.getvalue()
    assert 'Atlas' in shown and '2 memories' in shown and '[y/N]' in shown


@pytest.mark.parametrize('step', ['export', 'forget', 'import'])
@pytest.mark.parametrize('answer', ['n', None])
def test_a_plan_not_approved_says_what_stayed_unchanged(monkeypatch, step, answer):
    from daecore.transfer.export import ExportPreview
    from daecore.transfer.import_flow import ImportPreview
    from daecore.transfer.snapshot import pending_forget_refusal

    stream = StringIO()
    monkeypatch.setattr(sys, 'stderr', stream)
    counts = {'records': 2, 'preserved_records': 2, 'converted_native_records': 0, 'combined_native_duplicates': 0}
    manifest = SimpleNamespace(device_label='Laptop', created_at='2026-11-18T00:00:00+00:00', counts=counts)

    def respond():
        if answer is None:
            raise EOFError
        return answer

    with transfer.FileScreen(stream=stream) as screen:
        if step == 'export':
            assert not screen.approve_export(ExportPreview('E:/', manifest, 0, ()), input_fn=respond)
            outcome = ExportOutcome(False, 'export cancelled', refusal_code='declined')
        elif step == 'forget':
            request = SimpleNamespace(status='pending', execute_after='2026-11-14T09:00:00Z', record_count=2,
                                      scope={'kind': 'workspace', 'workspace_label': 'Atlas'})
            assert not screen.approve_forget(request, input_fn=respond)
            refusal = pending_forget_refusal(1)
            outcome = ExportOutcome(False, refusal.reason, refusal_code=refusal.code, recovery_command=refusal.repair)
        else:
            assert not screen.approve_import(ImportPreview(manifest, 2, 0, 0, 0, 0), input_fn=respond)
            outcome = ImportOutcome(False, 'Adding memories was cancelled', refusal_code='declined')
        assert screen.finish(outcome) == exit_codes.FAILED
    shown = stream.getvalue()
    verdict = 'Cancelled' if answer == 'n' else ('Import' if step == 'import' else 'Export') + ' did not finish'
    unchanged = 'No memories were added' if step == 'import' else 'No export file was saved'
    assert verdict in shown and unchanged in shown
    # A no needs no repair, and these commands have no --yes to suggest.
    assert 'fix:' not in shown and '--yes' not in shown
    assert ('Not approved' in shown and 'input closed before an answer' in shown) is (answer is None)


@pytest.mark.parametrize('step', ['export', 'import'])
def test_ctrl_c_at_the_plan_question_cancels_the_command(step):
    from daecore.transfer.export import ExportPreview
    from daecore.transfer.import_flow import ImportPreview

    counts = {'records': 2, 'preserved_records': 2, 'converted_native_records': 0, 'combined_native_duplicates': 0}
    manifest = SimpleNamespace(device_label='Laptop', created_at='2026-11-18T00:00:00+00:00', counts=counts)

    def interrupt():
        raise KeyboardInterrupt

    # Unlike the forget offer, where it means no, Ctrl-C here reaches the command, which exits as cancelled.
    with pytest.raises(KeyboardInterrupt), transfer.FileScreen(stream=StringIO()) as screen:
        if step == 'export':
            screen.approve_export(ExportPreview('E:/', manifest, 0, ()), input_fn=interrupt)
        else:
            screen.approve_import(ImportPreview(manifest, 2, 0, 0, 0, 0), input_fn=interrupt)


@pytest.mark.parametrize('answer,ok', [('yes', True), ('', False)])
def test_json_export_asks_on_the_terminal_without_progress(tmp_path, monkeypatch, capsys, terminal, answer, ok):
    from functools import partial

    from daecore.cli import main
    from daecore.transfer.export_file import KdfCost
    from tests.transfer._harness import TransferHomes

    homes = TransferHomes(tmp_path)
    doomed, kept = homes.seed_source(imported=False, owned=2)['records']
    homes.schedule_source_forget(doomed.id)
    monkeypatch.setattr(transfer, 'export_memories', partial(transfer.export_memories, kdf_cost=KdfCost(64, 1, 1)))
    monkeypatch.setattr(sys, 'argv', ['daecore', 'memory', 'export', str(homes.exchange), '--json'])
    with homes.as_source(), terminal(answers=f'{answer}\ny\n'), pytest.raises(SystemExit) as exited:
        main()
    streams = capsys.readouterr()
    assert exited.value.code == (exit_codes.OK if ok else exit_codes.FAILED), streams
    assert json.loads(streams.out)['ok'] is ok
    assert "Erase this memory now, before exporting? It can't be undone. [y/N]" in streams.err
    assert 'Running forget requests' not in streams.err
    records = homes.read_store(homes.source, homes.source_user)['records']
    assert kept.id in records and (doomed.id in records) != ok


@pytest.fixture
def import_command(tmp_path, terminal, monkeypatch, capsys):
    from datetime import timedelta, timezone

    from daecore import time_utils
    from daecore.cli import main
    from daecore.local_zone import tzinfo_zone
    from tests.transfer._harness import TransferHomes

    zone = timezone(timedelta(hours=-5))
    calendar = time_utils.LocalCalendar(tzinfo_zone(zone))
    monkeypatch.setattr(time_utils, 'calendar', lambda: calendar)
    monkeypatch.chdir(tmp_path)
    homes = TransferHomes(tmp_path)
    homes.seed_source(imported=False, owned=1)
    homes.prepare_destination()

    def run(json_mode, expected_code):
        exported, code = homes.export()
        assert exported.ok, exported.detail
        monkeypatch.setattr(transfer, 'read_export_code', lambda *a, **kw: code.reveal())
        argv = ['daecore', 'memory', 'import', str(exported.path)]
        monkeypatch.setattr(sys, 'argv', argv + (['--json'] if json_mode else []))
        with homes.receiving(), terminal(), pytest.raises(SystemExit) as result:
            main()
        streams = capsys.readouterr()
        assert result.value.code == exit_codes.FAILED, streams
        if json_mode:
            refused = json.loads(streams.out)
            assert refused['refusal_code'] == expected_code
            return refused['detail']
        # The screen as shown, with styles applied: a styled line break puts escape codes between words.
        return ' '.join(' '.join(terminal_screen(streams.out + streams.err)).split())

    return homes, run


@pytest.mark.parametrize('json_mode', [False, True])
@pytest.mark.parametrize('command', ['export', 'import'])
def test_prompt_times_follow_the_command_output_mode(tmp_path, terminal, monkeypatch, capsys, command, json_mode):
    from datetime import datetime, timedelta, timezone
    from unittest.mock import Mock

    from daecore import term, time_utils
    from daecore.config import load_config
    from daecore.local_zone import tzinfo_zone
    from daecore.memory.forget import find_request
    from tests.transfer._harness import TransferHomes, cli_operation

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    homes = TransferHomes(tmp_path)
    record, = homes.seed_source(imported=False, owned=1)['records']
    if command == 'export':
        request_id = homes.schedule_source_forget(record.id)
        with homes.as_source():
            instant = find_request(load_config(), request_id).execute_after
        prefix, path, device = '1 memory · erased after ', homes.exchange, homes.as_source
    else:
        homes.prepare_destination()
        approval = Mock(return_value=True)
        exported, code = homes.export(approve=approval)
        assert exported.ok, exported.detail
        instant = datetime.fromisoformat(approval.call_args.args[0].manifest.created_at)
        monkeypatch.setattr(transfer, 'read_export_code', lambda *a, **kw: code.reveal())
        prefix, path, device = ', exported ', exported.path, homes.receiving

    args = build_parser().parse_args(['memory', command, str(path)] + (['--json'] if json_mode else []))
    with device(), cli_operation(f'memory {command}'), terminal('n\n'):
        assert args.memory_func(args) == exit_codes.FAILED
    streams = capsys.readouterr()
    if json_mode:
        assert not json.loads(streams.out)['ok']
        assert prefix + local.show(instant) in ' '.join(streams.err.split())
    else:
        assert prefix + term.format_when(instant) in ' '.join(streams.out.split())


@pytest.mark.parametrize('json_mode', [False, True])
def test_import_names_the_busy_store_holder_in_local_time(import_command, monkeypatch, json_mode):
    import subprocess
    from datetime import timedelta, timezone
    from functools import partial

    from daecore.memory.canonical import access_lock
    from tests.transfer._harness import DESTINATION_USER

    homes, run = import_command
    # The child holds the real store lease until the test closes its input.
    program = """
import os, sys
from pathlib import Path
from daecore.memory.canonical.access_lock import store_access
home = Path(sys.argv[1])
with store_access(home, operation='memory backup'):
    print(os.getpid(), flush=True)
    sys.stdin.read()
"""
    monkeypatch.setattr(access_lock, 'store_access', partial(access_lock.store_access, timeout_seconds=0.1))
    with subprocess.Popen([sys.executable, '-c', program, str(homes.destination)],
                          env=homes.env_for(homes.destination, DESTINATION_USER), stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as child:
        pid = int(child.stdout.readline())
        with pytest.raises(access_lock.StoreAccessBusyError) as refused, access_lock.store_access(
            homes.destination, operation='memory import', timeout_seconds=0,
        ):
            pytest.fail('the other process lost its store lease')
        holder = refused.value.holder
        assert str(refused.value).endswith(f'memory backup in process {pid} since {holder.since_utc}')
        detail = run(json_mode, 'destination_busy')
    assert child.returncode == 0
    local = holder.since.astimezone(timezone(timedelta(hours=-5)))
    shown = local.isoformat(timespec='seconds') if json_mode else f'{local.day} {local:%b %H:%M}'
    assert f'memory backup in process {pid} since {shown}' in detail
    assert holder.since_utc.endswith('Z') and holder.since_utc not in detail


@pytest.mark.parametrize('json_mode', [False, True])
def test_import_shows_both_clock_refusal_times_locally(import_command, monkeypatch, json_mode):
    from datetime import UTC, datetime, timedelta

    from daecore import time_utils

    homes, run = import_command
    monkeypatch.setattr(time_utils, 'utc_now', lambda: datetime(2026, 10, 22, 2, 52, tzinfo=UTC))
    homes.skew_source_clock_forward(ahead=timedelta(days=2))
    detail = run(json_mode, 'source_clock_skew')
    exported = '2026-10-23T21:52:00-05:00' if json_mode else '23 Oct 21:52'
    here = '2026-10-21T21:52:00-05:00' if json_mode else '21 Oct 21:52'
    assert f'the exporting device dates this memory {exported}' in detail
    assert f'ahead of this device ({here})' in detail
    assert 'No memories were added' in detail
    assert '02:52:00Z' not in detail


def test_parser_accepts_the_two_file_commands():
    parser = build_parser()
    assert parser.parse_args(['memory', 'export']).folder == '.'
    assert parser.parse_args(['memory', 'export', 'usb']).folder == 'usb'
    assert parser.parse_args(['memory', 'import', 'saved.dae']).file == 'saved.dae'
    for args in (['import'], ['import', 'saved.dae', '--code', 'words'], ['export', '--yes'],
                 ['receive', 'saved.dae'], ['send', 'saved.dae']):
        with pytest.raises(SystemExit) as refused:
            parser.parse_args(['memory', *args])
        assert refused.value.code == 2


@pytest.mark.parametrize('classifier', [False, True])
def test_import_help_ends_with_the_local_agent_memory_command(classifier, capsys):
    parser = build_parser(classifier_installed=classifier)
    with pytest.raises(SystemExit) as help_exit:
        parser.parse_args(['memory', 'import', '--help'])
    assert help_exit.value.code == 0
    help_text = ' '.join(capsys.readouterr().out.replace('`', '').split())
    assert help_text.endswith('For Claude Code or Codex agent memory on this device, run daecore sources -v, '
                              'then daecore sync connect SOURCE with the source reference it shows.')


def test_the_cli_cannot_lower_export_key_derivation_cost():
    with pytest.raises(SystemExit) as refused:
        build_parser().parse_args(['memory', 'export', '--kdf-cost', '1'])
    assert refused.value.code == 2


@pytest.mark.parametrize('name', ['export', 'import'])
def test_operation_claims_for_file_commands(name):
    args = build_parser().parse_args(['memory', name, 'file'])
    assert cli_entrypoint_path(args) == f'memory {name}'
    descriptor = descriptor_for(operation_type_for_cli(args))
    assert descriptor.permits(Authority.CANONICAL_STORE, Effect.OBSERVE)
    assert not descriptor.permits(Authority.CANONICAL_STORE, Effect.MUTATE)
    assert descriptor.permits(Authority.KEY_MATERIAL, Effect.MUTATE) == (name == 'import')
    assert descriptor.permits(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    if name == 'export':
        assert WHILE_DISABLED_POLICY[descriptor.operation_type].permitted_claims == frozenset(descriptor.authorities)


@pytest.mark.parametrize('name', ['export', 'import'])
@pytest.mark.parametrize('machine', [False, True])
def test_noninteractive_commands_refuse_before_loading_configuration(name, machine, monkeypatch, capsys):
    monkeypatch.setattr(transfer, 'load_config', lambda: pytest.fail('loaded before checking terminal'))
    args = build_parser().parse_args(['memory', name, 'file'] + (['--json'] if machine else []))
    assert args.memory_func(args) == exit_codes.USAGE
    streams = capsys.readouterr()
    if machine:
        assert json.loads(streams.out)['refusal_code'] == 'usage'
        assert 'interactive terminal' in json.loads(streams.out)['detail']
    else:
        assert streams.out == ''
        assert 'interactive terminal' in streams.err


@pytest.mark.parametrize('name', ['export', 'import'])
def test_operator_sees_one_scope_prompt_and_code_never_enters_json(monkeypatch, capsys, terminal, name):
    from pathlib import Path

    code = ExportCode.generate()
    manifest = SimpleNamespace(device_label='Test device', created_at='2026-11-18T00:00:00Z', counts={'records': 2, 'converted_native_records': 0, 'combined_native_duplicates': 0})
    monkeypatch.setattr(transfer, 'load_config', lambda: object())
    calls = []
    if name == 'export':
        def engine(config, *, folder, approve, approve_forget, show_code, progress):
            assert progress is None
            calls.append(folder)
            assert approve(SimpleNamespace(manifest=manifest, folder=folder, withheld_native_records=0))
            outcome = ExportOutcome(True, 'Saved export file', path=folder.resolve() / 'file.dae')
            show_code(code, outcome)
            return outcome
        monkeypatch.setattr(transfer, 'export_memories', engine)
    else:
        monkeypatch.setattr(transfer, 'read_export_code', lambda *args, **kwargs: code.reveal())

        def engine(config, *, file, enter_code, approve, approve_link, progress, show_time, offer_delete):
            assert progress is None
            assert offer_delete is None
            calls.append(file)
            assert enter_code(1, None) == code.reveal()
            assert approve(SimpleNamespace(manifest=manifest, new_records=1, already_here=0, skipped_records=0,
                                           withheld_records=1, removed_links=0, space=(), project_offers=()))
            return ImportOutcome(True, 'Saved memories added', exporting_device='Test device', counts={'records': 1},
                                 verified=True, file_disposition='kept')
        monkeypatch.setattr(transfer, 'import_memories', engine)
    args = build_parser().parse_args(['memory', name, 'choice', '--json'])
    with terminal():
        assert args.memory_func(args) == exit_codes.OK
    assert calls == [Path('choice')]
    streams = capsys.readouterr()
    assert json.loads(streams.out)['ok']
    assert code.reveal() not in streams.out
    assert streams.err.count('[y/N]') == 1
    if name == 'export':
        assert 'Memories' in streams.err and '2' in streams.err
        assert 'documents, settings and agent app connections' in streams.err
        assert f'\n\nCode: {code.reveal()}\n\n' in streams.err
    else:
        assert json.loads(streams.out)['file_disposition'] == 'kept'
        assert 'Delete the export file' not in streams.err
        assert code.reveal() not in streams.err
        assert 'Not included' in streams.err and 'documents' in streams.err
        assert 'Test device, exported' in streams.err
        assert '1 memory to your saved memories' in streams.err
        assert 'Withheld' in streams.err and '1 memory this device erased' in streams.err


def test_json_project_approval_uses_the_terminal_and_preserves_a_decline(tmp_path, monkeypatch, capsys, terminal):
    from daecore.memory.store import MemoryStore
    from daecore.workspace.registry import load_registry
    from tests.transfer._harness import TransferHomes, cli_operation
    from tests.transfer._project_fixture import seed_linkable_project

    homes = TransferHomes(tmp_path)
    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    seed_linkable_project(homes)
    exported, code = homes.export()
    assert exported.ok, exported.detail
    monkeypatch.setattr(transfer, 'read_export_code', lambda *_args, **_kwargs: code.reveal())
    args = build_parser().parse_args(['memory', 'import', str(exported.path), '--json'])
    capsys.readouterr()
    with homes.receiving() as config, cli_operation('memory import'), terminal('y\n\n'):
        assert args.memory_func(args) == exit_codes.OK
    streams = capsys.readouterr()
    result = json.loads(streams.out)
    assert result['counts']['records'] == 1 and result['file_disposition'] == 'kept'
    # The plan's question comes first; the link offer follows it.
    assert streams.err.index('Add 1 memory from ') < streams.err.index('Link Destination')
    assert streams.err.count('[y/N]') == 2 and 'Updating search' not in streams.err
    assert code.reveal() not in streams.out + streams.err
    from contextlib import closing

    with homes.as_destination(), closing(MemoryStore(config)) as store:
        assert store.database.project_view(load_registry()).descriptors['ws-original'].linked_id is None


@pytest.mark.parametrize('fault', ['write', 'flush'])
def test_showing_the_code_reports_a_failed_terminal_write(monkeypatch, fault):
    stream = StringIO()

    def closed(*args):
        raise BrokenPipeError('terminal closed')

    monkeypatch.setattr(stream, fault, closed)
    monkeypatch.setattr(sys, 'stderr', stream)
    with pytest.raises(BrokenPipeError, match='terminal closed'):
        transfer.show_export_code(ExportCode.generate(), stream=stream)


def test_entered_code_is_visible_then_erased():
    import subprocess

    # Bound the native terminal event loop, even if the host cannot create it.
    subprocess.run([sys.executable, '-c', 'from tests.cli.test_transfer_cli import drive_code_prompt; drive_code_prompt()'],
                   check=True, timeout=25)


def drive_code_prompt():
    from threading import Event, Thread
    from unittest.mock import patch

    from prompt_toolkit.application.current import create_app_session
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output.vt100 import Vt100_Output

    words = 'sample-words-for-visible-input'
    visible = Event()

    class Terminal(StringIO):
        def write(self, text):
            if words in text:
                visible.set()
            return super().write(text)

    stream = Terminal()
    output = Vt100_Output(stream, lambda: Size(rows=25, columns=80), enable_cpr=False)
    with (patch('prompt_toolkit.output.defaults.create_output', return_value=output),
          create_pipe_input() as pipe, create_app_session(input=pipe, output=output)):
        def type_code():
            pipe.send_text(words)
            visible.wait(timeout=5)
            pipe.send_text('\r')

        typing = Thread(target=type_code)
        typing.start()
        try:
            assert transfer.enter_export_code(1, None, stream=stream) == words
        finally:
            typing.join(timeout=5)
    assert visible.is_set()
    assert '\x1b[J' in stream.getvalue().split(words)[-1]


def test_refusal_preserves_the_repair_command(monkeypatch, capsys, terminal):
    monkeypatch.setattr(transfer, 'load_config', lambda: object())
    monkeypatch.setattr(transfer, 'import_memories', lambda *a, **k: ImportOutcome(
        False, 'Storage unavailable', refusal_code='destination_not_ready', recovery_command='daecore doctor',
    ))
    args = build_parser().parse_args(['memory', 'import', 'file'])
    with terminal():
        assert args.memory_func(args) == exit_codes.FAILED
    streams = capsys.readouterr()
    assert 'Storage unavailable' in streams.err and 'daecore doctor' in streams.err
