"""The `memory receive` / `memory send` command boundary.

The engine is proven under ``tests/transfer``; these tests pin the thin
adapters: argument parsing, the retired spellings, the interactive-only
contract, and the ``--json`` rendering of the typed outcome.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.cli.parser.builder import build_parser
from daecore.config import ResourcesConfig
from daecore.transfer.contracts import TransferOutcome


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        ('192.0.2.10', ('192.0.2.10', None)),
        ('192.0.2.10:7700', ('192.0.2.10', 7700)),
        ('laptop.lan', ('laptop.lan', None)),
        ('laptop.lan:443', ('laptop.lan', 443)),
        ('[fd00::10]', ('fd00::10', None)),
        ('[fd00::10]:7700', ('fd00::10', 7700)),
        ('  10.0.0.5:1  ', ('10.0.0.5', 1)),
    ],
)
def test_listen_addresses_parse_to_host_and_optional_port(value, expected) -> None:
    from daecore.cli.commands.memory.transfer import parse_listen

    assert parse_listen(value) == expected


@pytest.mark.parametrize(
    'value',
    ['', ':7700', 'host:', 'host:0', 'host:70000', 'host:abc', 'fd00::10', '[fd00::10', '[fd00::10]x', 'a b'],
)
def test_malformed_listen_addresses_are_refused(value) -> None:
    from daecore.cli.commands.memory.transfer import parse_listen

    with pytest.raises(ValueError):
        parse_listen(value)


def test_the_parser_accepts_only_the_direct_transfer_spellings() -> None:
    parser = build_parser()

    args = parser.parse_args(['memory', 'receive', 'receive.json', '--listen', '192.0.2.10:7700'])
    assert (args.memory_cmd, args.receive_file, args.listen, args.json) == ('receive', 'receive.json', '192.0.2.10:7700', False)
    args = parser.parse_args(['memory', 'send', 'receive.json', '--json'])
    assert (args.memory_cmd, args.receive_file, args.json) == ('send', 'receive.json', True)

    for retired in (
        ['memory', 'receive', 'receive.json'],
        ['memory', 'receive', 'archive', 'memory.tar.gz'],
        ['memory', 'receive', 'receive.json', '--listen', 'h', '--force'],
        ['memory', 'receive', 'receive.json', '--listen', 'h', '--confirm-decrypt-import'],
        ['memory', 'receive', 'receive.json', '--listen', 'h', '--yes'],
        ['memory', 'send', '--format', 'portable', 'memory.tar.gz'],
        ['memory', 'send', 'receive.json', '--exclude-conversations'],
        ['memory', 'send', 'receive.json', '--non-interactive'],
        ['memory', 'send', 'receive.json', '--confirm-decrypt-export'],
        ['memory', 'send', 'receive.json', '--yes'],
    ):
        with pytest.raises(SystemExit) as refused:
            parser.parse_args(retired)
        assert refused.value.code == 2, retired


def test_entrypoint_paths_and_operation_types_name_the_transfer_leaves() -> None:
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import (
        CLI_ENTRYPOINT_OPERATION_TYPES,
        cli_entrypoint_path,
        descriptor_for,
        operation_type_for_cli,
    )

    parser = build_parser()
    importing = parser.parse_args(['memory', 'receive', 'r.json', '--listen', 'h'])
    exporting = parser.parse_args(['memory', 'send', 'r.json'])
    assert cli_entrypoint_path(importing) == 'memory receive'
    assert cli_entrypoint_path(exporting) == 'memory send'
    assert 'memory receive archive' not in CLI_ENTRYPOINT_OPERATION_TYPES
    importer = descriptor_for(operation_type_for_cli(importing))
    exporter = descriptor_for(operation_type_for_cli(exporting))
    assert importer.permits(Authority.NETWORK, Effect.MUTATE)
    assert importer.permits(Authority.KEY_MATERIAL, Effect.MUTATE)
    assert importer.permits(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    assert not importer.permits(Authority.CANONICAL_STORE, Effect.MUTATE)
    assert exporter.permits(Authority.NETWORK, Effect.MUTATE)
    assert exporter.permits(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    assert not exporter.permits(Authority.CANONICAL_STORE, Effect.MUTATE)
    assert not exporter.permits(Authority.KEY_MATERIAL, Effect.MUTATE)


def test_help_names_the_listen_address_and_no_retired_flag(capsys) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(['memory', 'receive', '--help'])
    rendered = capsys.readouterr().out
    assert '--listen HOST[:PORT]' in rendered
    assert 'RECEIVE_FILE' in rendered.upper()
    for retired in ('--force', '--non-interactive', '--confirm-decrypt', 'archive'):
        assert retired not in rendered


def _args(**fields):
    base = {'receive_file': 'receive.json', 'json': False, 'listen': '127.0.0.1'}
    base.update(fields)
    return SimpleNamespace(**base)


@pytest.mark.parametrize('json_mode', [False, True])
@pytest.mark.parametrize('command', ['cmd_send', 'cmd_receive'])
def test_transfer_prompts_show_local_expiry_without_changing_the_request(monkeypatch, capsys, command, json_mode):
    from datetime import UTC, datetime, timedelta, timezone
    from pathlib import Path

    from daecore import time_utils
    from daecore.cli.commands.memory import transfer
    from daecore.local_zone import tzinfo_zone
    from daecore.transfer.contracts import Endpoint, ReceiveRequest
    from daecore.transfer.request import receive_file_bytes

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    monkeypatch.setattr(time_utils, 'utc_now', lambda: datetime(2026, 11, 1, tzinfo=UTC))
    request = ReceiveRequest('b' * 64, datetime(2026, 10, 22, 2, 52, tzinfo=UTC),
                             Endpoint('192.0.2.10', 7700), b'\x30\x00', 'c' * 64, 'd' * 64)
    original = receive_file_bytes(request)

    def send(_config, *, approve_recipient, **_kwargs):
        approve_recipient(request)
        return TransferOutcome(False, 'source', 'declined', refusal_code='approval_declined')

    def receive(_config, *, on_request_ready, **_kwargs):
        on_request_ready(request, Path('receive.json'), False)
        return TransferOutcome(False, 'destination', 'declined', refusal_code='approval_declined')

    monkeypatch.setattr(transfer, 'load_config', lambda: SimpleNamespace(resources=ResourcesConfig()))
    monkeypatch.setattr(transfer, '_interactive_ready', lambda _stream: True)
    monkeypatch.setattr(transfer, 'send_continuity', send)
    monkeypatch.setattr(transfer, 'receive_continuity', receive)
    monkeypatch.setattr('daecore.approval.term.confirm', lambda *_a, **_k: False)

    assert getattr(transfer, command)(_args(json=json_mode)) == exit_codes.FAILED
    captured = capsys.readouterr()
    # --json keeps exact times, its prompts on stderr included; a screen shows them as people read dates.
    assert ('2026-10-21T21:52:00-05:00' in captured.err) if json_mode else ('21 Oct 21:52' in captured.out)
    assert receive_file_bytes(request) == original
    if json_mode:
        assert 'schema_version' not in json.loads(captured.out)


@pytest.mark.parametrize('json_mode', [False, True])
def test_receiver_listening_progress_is_local_and_the_receive_file_is_unchanged(
    monkeypatch, tmp_path, capsys, json_mode,
):
    import socket
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore.cli.commands.memory import transfer
    from daecore.config import Config
    from daecore.local_zone import tzinfo_zone
    from daecore.transfer import receiver, request
    from daecore.transfer.contracts import TransferRefusal
    from daecore.workspace import registry
    from tests.transfer._harness import cli_operation

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    monkeypatch.setattr(time_utils, 'utc_now', lambda: datetime(2026, 11, 1, tzinfo=UTC))
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    config = Config(tmp_path, None, home / 'index.db', '', '', (), memory_root=home / 'memory')
    monkeypatch.setattr(transfer, 'load_config', lambda: config)
    monkeypatch.setattr(transfer, '_interactive_ready', lambda _stream: True)
    monkeypatch.setattr(registry, 'load_registry', lambda: registry.Registry((
        registry.WorkspaceEntry('ws-test', 'test', str(tmp_path)),
    )))
    fixed = datetime(2030, 1, 1, 2, 52, tzinfo=UTC)
    monkeypatch.setattr(receiver, 'new_receive_request',
                        lambda *, endpoint, now: request.new_receive_request(endpoint=endpoint, now=fixed))

    class Listener:
        def getsockname(self):
            return ('127.0.0.1', 7700)

        def settimeout(self, _timeout):
            pass

        def accept(self):
            raise TransferRefusal('approval_declined', 'stopped before accepting a connection')

        def close(self):
            pass

    monkeypatch.setattr(socket, 'getaddrinfo', lambda *_a, **_k: [
        (socket.AF_INET, socket.SOCK_STREAM, 0, '', ('127.0.0.1', 7700)),
    ])
    monkeypatch.setattr(socket, 'create_server', lambda *_a, **_k: Listener())
    receive_file = tmp_path / 'receive.json'
    with cli_operation('memory receive'):
        assert transfer.cmd_receive(_args(receive_file=str(receive_file), json=json_mode)) == exit_codes.FAILED
    captured = capsys.readouterr()
    # --json keeps the exact time; a screen shows it as people read dates.
    assert ('127.0.0.1:7700 until 2029-12-31T22:52:00-05:00' in captured.err if json_mode
            else '127.0.0.1:7700 until 31 Dec 2029 22:52' in captured.out)
    document = json.loads(receive_file.read_bytes())
    assert document['expires_at'] == '2030-01-01T03:52:00Z'
    parsed, _digest = request.read_receive_file(receive_file)
    assert parsed.expected_fingerprint() == document['recipient_fingerprint']


@pytest.mark.parametrize('json_mode', [False, True])
def test_receiver_clock_refusal_is_local_but_the_wire_reason_stays_canonical(monkeypatch, capsys, json_mode):
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore.cli.commands.memory import transfer
    from daecore.local_zone import tzinfo_zone
    from daecore.transfer.publication import SourceClockSkewRefusal
    from daecore.transfer.wire import refusal_frame_fields

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    monkeypatch.setattr(time_utils, 'utc_now', lambda: datetime(2026, 11, 1, tzinfo=UTC))
    refusal = SourceClockSkewRefusal(
        datetime(2026, 10, 24, 2, 52, tzinfo=UTC), datetime(2026, 10, 22, 2, 52, tzinfo=UTC),
    )
    canonical = refusal_frame_fields(refusal)

    def refuse():
        raise refusal

    # A typed refusal at the engine boundary needs no daemon or peer connection.
    monkeypatch.setattr('daecore.daemon.automatic_recovery.attempt_automatic_maintenance_recovery', refuse)
    monkeypatch.setattr(transfer, 'load_config', lambda: SimpleNamespace(resources=ResourcesConfig()))
    monkeypatch.setattr(transfer, '_interactive_ready', lambda _stream: True)
    assert transfer.cmd_receive(_args(json=json_mode)) == exit_codes.FAILED
    captured = capsys.readouterr()
    detail = json.loads(captured.out)['detail'] if json_mode else captured.err
    assert ('2026-10-23T21:52:00-05:00' if json_mode else '23 Oct 21:52') in detail
    assert ('2026-10-21T21:52:00-05:00' if json_mode else '21 Oct 21:52') in detail
    assert 'Nothing was published' in detail
    assert refusal_frame_fields(refusal) == canonical
    assert '2026-10-24T02:52:00Z' in canonical['reason']
    assert '2026-10-22T02:52:00Z' in canonical['reason']


@pytest.mark.parametrize('json_mode', [False, True])
def test_receiver_busy_store_refusal_shows_its_holder_locally(monkeypatch, capsys, json_mode):
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore._exclusive_lock import LockHolder
    from daecore.cli.commands.memory import transfer
    from daecore.local_zone import tzinfo_zone
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.transfer.contracts import TransferRefusal

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    monkeypatch.setattr(time_utils, 'utc_now', lambda: datetime(2026, 11, 1, tzinfo=UTC))
    busy = StoreAccessBusyError.held(
        'waited 1 s for the store lease', LockHolder(4242, datetime(2026, 10, 22, 2, 52, tzinfo=UTC), 'memory receive'))
    # As publication refuses while another process holds the destination store.
    refusal = TransferRefusal('destination_busy', f'another process holds the destination store: {busy}')
    refusal.__cause__ = busy

    def refuse():
        raise refusal

    monkeypatch.setattr('daecore.daemon.automatic_recovery.attempt_automatic_maintenance_recovery', refuse)
    monkeypatch.setattr(transfer, 'load_config', lambda: SimpleNamespace(resources=ResourcesConfig()))
    monkeypatch.setattr(transfer, '_interactive_ready', lambda _stream: True)
    assert transfer.cmd_receive(_args(json=json_mode)) == exit_codes.FAILED
    captured = capsys.readouterr()
    detail = json.loads(captured.out)['detail'] if json_mode else captured.err
    shown = '2026-10-21T21:52:00-05:00' if json_mode else '21 Oct 21:52'
    assert f'memory receive in process 4242 since {shown}' in ' '.join(detail.split())
    assert '02:52:00Z' not in detail
    assert refusal.reason.endswith('since 2026-10-22T02:52:00Z')


@pytest.mark.parametrize('command', ['cmd_receive', 'cmd_send'])
def test_a_non_interactive_terminal_is_refused_before_any_engine_call(monkeypatch, capsys, command) -> None:
    from daecore.cli.commands.memory import transfer as transfer_commands

    monkeypatch.setattr(transfer_commands, '_interactive_ready', lambda _chrome: False)
    monkeypatch.setattr(transfer_commands, 'load_config', lambda: SimpleNamespace(resources=ResourcesConfig()))
    monkeypatch.setattr(transfer_commands, 'receive_continuity', lambda *a, **k: pytest.fail('engine called'))
    monkeypatch.setattr(transfer_commands, 'send_continuity', lambda *a, **k: pytest.fail('engine called'))

    rc = getattr(transfer_commands, command)(_args(json=True))

    captured = capsys.readouterr()
    assert rc == exit_codes.USAGE
    payload = json.loads(captured.out)
    assert payload['ok'] is False
    assert payload['refusal_code'] == 'usage'
    assert 'interactive terminal' in payload['detail']
    assert 'schema_version' not in payload

    rc = getattr(transfer_commands, command)(_args(json=False))
    captured = capsys.readouterr()
    assert rc == exit_codes.USAGE
    assert captured.out == ''
    assert 'interactive terminal' in captured.err


def test_redirected_human_output_is_not_treated_as_an_interactive_approval_channel(
    monkeypatch, capsys,
) -> None:
    from daecore.cli.commands.memory import transfer as transfer_commands

    probes: list[object] = []

    def _only_input_is_console(stream) -> bool:
        probes.append(stream)
        return len(probes) == 1

    monkeypatch.setattr(transfer_commands, '_stream_is_console', _only_input_is_console)
    monkeypatch.setattr(transfer_commands, 'load_config', lambda: SimpleNamespace(resources=ResourcesConfig()))
    monkeypatch.setattr(
        transfer_commands,
        'send_continuity',
        lambda *args, **kwargs: pytest.fail('engine called'),
    )

    rc = transfer_commands.cmd_send(_args(json=False))

    captured = capsys.readouterr()
    assert rc == exit_codes.USAGE
    assert len(probes) == 2
    assert captured.out == ''
    assert 'interactive terminal' in captured.err


def test_a_malformed_listen_address_is_a_usage_error(monkeypatch, capsys) -> None:
    from daecore.cli.commands.memory import transfer as transfer_commands

    monkeypatch.setattr(transfer_commands, 'load_config', lambda: SimpleNamespace(resources=ResourcesConfig()))

    rc = transfer_commands.cmd_receive(_args(listen='host:99999', json=True))

    assert rc == exit_codes.USAGE
    assert json.loads(capsys.readouterr().out)['refusal_code'] == 'usage'


def test_json_renders_the_typed_outcome_on_stdout_only(monkeypatch, capsys) -> None:
    from daecore.cli.commands.memory import transfer as transfer_commands

    outcome = TransferOutcome(
        ok=True,
        role='destination',
        detail='continuity was received, published, and verified',
        request_id='a' * 64,
        endpoint='127.0.0.1:7700',
        receive_file='receive.json',
        counts={
            'records': 3, 'preserved_records': 2, 'converted_native_records': 2,
            'combined_native_duplicates': 1, 'corrections': 0, 'events': 3,
        },
        verified=True,
        request_consumed=True,
    )
    seen: dict[str, object] = {}

    def _receive(config, **kwargs):
        seen.update(kwargs)
        kwargs['progress']('listening', '127.0.0.1:7700 until later')
        return outcome

    monkeypatch.setattr(transfer_commands, '_interactive_ready', lambda _chrome: True)
    monkeypatch.setattr(transfer_commands, 'load_config', lambda: SimpleNamespace(resources=ResourcesConfig()))
    monkeypatch.setattr(transfer_commands, 'receive_continuity', _receive)

    rc = transfer_commands.cmd_receive(_args(listen='127.0.0.1:7700', json=True))

    captured = capsys.readouterr()
    assert rc == exit_codes.OK
    assert json.loads(captured.out) == outcome.to_dict()
    assert 'listening' in captured.err
    assert (seen['listen_host'], seen['listen_port']) == ('127.0.0.1', 7700)
    assert str(seen['receive_file']) == 'receive.json'


def test_second_hop_does_not_report_historical_conversions_as_new(capsys) -> None:
    from daecore import exit_codes, term
    from daecore.cli.commands.memory import transfer as transfer_commands

    outcome = TransferOutcome(
        ok=True,
        role='destination',
        detail='continuity was received, published, and verified',
        offered_counts={
            'records': 3,
            'preserved_records': 3,
            'converted_native_records': 0,
            'combined_native_duplicates': 0, 'corrections': 0,
            'events': 4,
        },
        counts={
            'records': 3,
            'converted_records': 2, 'corrections': 0,
            'events': 4,
        },
    )

    with term.lifecycle('Transfer') as flow:
        rc = transfer_commands._finish(outcome, as_json=False, flow=flow)

    captured = capsys.readouterr()
    assert rc == exit_codes.OK
    assert 'native memory converted' not in captured.err
    assert 'Memories received' in captured.out and '3 memory records' in captured.out


def test_source_completion_does_not_claim_its_own_memory_was_converted(capsys) -> None:
    from daecore import exit_codes, term
    from daecore.cli.commands.memory import transfer as transfer_commands

    outcome = TransferOutcome(
        ok=True,
        role='source',
        detail='continuity was sent and verified',
        offered_counts={
            'records': 2,
            'preserved_records': 1,
            'converted_native_records': 1,
            'combined_native_duplicates': 0, 'corrections': 0,
            'events': 2,
        },
        counts={
            'records': 2,
            'converted_records': 1, 'corrections': 0,
            'events': 2,
        },
    )

    with term.lifecycle('Transfer') as flow:
        rc = transfer_commands._finish(outcome, as_json=False, flow=flow)

    captured = capsys.readouterr()
    assert rc == exit_codes.OK
    assert 'native memory converted' not in captured.err
    assert 'ordinary owned memory here' not in captured.err
    assert 'Memories sent' in captured.out and '2 memory records' in captured.out


def test_a_refused_transfer_exits_failed_and_names_the_repair(monkeypatch, capsys) -> None:
    from daecore.cli.commands.memory import transfer as transfer_commands

    outcome = TransferOutcome(
        ok=False,
        role='source',
        detail='the receive request has expired; create a new one on the destination',
        refusal_code='request_expired',
        receive_file='receive.json',
        recovery_command='daecore memory receive RECEIVE_FILE --listen HOST',
    )
    monkeypatch.setattr(transfer_commands, '_interactive_ready', lambda _chrome: True)
    monkeypatch.setattr(transfer_commands, 'load_config', lambda: SimpleNamespace(resources=ResourcesConfig()))
    monkeypatch.setattr(transfer_commands, 'send_continuity', lambda *a, **k: outcome)

    rc = transfer_commands.cmd_send(_args())
    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert 'request expired' in captured.err
    assert 'fix:' in captured.err

    rc = transfer_commands.cmd_send(_args(json=True))
    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert json.loads(captured.out)['refusal_code'] == 'request_expired'


@pytest.mark.parametrize('host', ['192.0.2.10', 'fe80::1%\x1b[2J', 'fe80::1%\u202espoof'])
def test_recipient_approval_is_the_interactive_confirm_prompt(monkeypatch, capsys, host) -> None:
    from datetime import UTC, datetime

    from daecore.cli.commands.memory import transfer as transfer_commands
    from daecore.transfer.contracts import Endpoint, ReceiveRequest

    request = ReceiveRequest(
        request_id='b' * 64,
        expires_at=datetime(2030, 1, 1, tzinfo=UTC),
        endpoint=Endpoint(host, 7700),
        certificate_der=b'\x30\x00',
        certificate_sha256='c' * 64,
        recipient_fingerprint='d' * 64,
    )
    prompts: list[str] = []

    def _send(config, *, receive_file, approve_recipient, progress):
        approved = approve_recipient(request)
        return TransferOutcome(ok=approved, role='source', detail='done' if approved else 'declined', refusal_code=None if approved else 'approval_declined')

    monkeypatch.setattr(transfer_commands, '_interactive_ready', lambda _chrome: True)
    monkeypatch.setattr(transfer_commands, 'load_config', lambda: SimpleNamespace(resources=ResourcesConfig()))
    monkeypatch.setattr(transfer_commands, 'send_continuity', _send)
    monkeypatch.setattr(
        'daecore.approval.term.confirm',
        lambda prompt, **_kwargs: prompts.append(prompt) or False,
    )

    rc = transfer_commands.cmd_send(_args())

    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert len(prompts) == 1 and 'recipient' in prompts[0]
    # Both screens show the same first sixteen characters, which people compare at a glance.
    assert 'dddd dddd dddd dddd' in captured.out and 'dddd dddd dddd dddd dddd' not in captured.out
    assert 'becomes ordinary owned memory' in captured.out
    assert 'corpus files are not moved' in captured.out
    assert '\x1b[2J' not in captured.out and '\u202e' not in captured.out
    if '\x1b' in host:
        assert '\\x1b[2J' in captured.out
    if '\u202e' in host:
        assert '\\u202e' in captured.out


def test_the_source_shows_the_transfer_fingerprint_as_the_destination_does(monkeypatch, capsys) -> None:
    """The destination asks its operator whether the source shows exactly this value."""
    from daecore.cli.commands.memory import transfer as transfer_commands

    def _send(_config, *, progress, **_kwargs):
        progress('transfer_fingerprint', '9c0d1e2f' * 8)
        return TransferOutcome(ok=False, role='source', detail='declined', refusal_code='approval_declined')

    monkeypatch.setattr(transfer_commands, '_interactive_ready', lambda _chrome: True)
    monkeypatch.setattr(transfer_commands, 'load_config', lambda: SimpleNamespace(resources=ResourcesConfig()))
    monkeypatch.setattr(transfer_commands, 'send_continuity', _send)

    assert transfer_commands.cmd_send(_args()) == exit_codes.FAILED

    out = capsys.readouterr().out
    assert 'Transfer fingerprint — 9c0d 1e2f 9c0d 1e2f' in out
    assert '9c0d 1e2f 9c0d 1e2f 9c0d' not in out and '9c0d1e2f' not in out


def test_transfer_approval_shows_the_offer_and_its_fingerprint_before_asking(monkeypatch, capsys) -> None:
    """The destination compares this fingerprint with the source's before accepting anything."""
    from daecore.cli.commands.memory import transfer as transfer_commands
    from daecore.transfer.receiver import TransferPresentation

    counts = {'records': 3, 'preserved_records': 1, 'converted_native_records': 2,
              'combined_native_duplicates': 0, 'corrections': 0, 'events': 4}
    prompts: list[str] = []

    def _receive(_config, *, approve_transfer, **_kwargs):
        approved = approve_transfer(TransferPresentation(
            transfer_fingerprint='e' * 64, manifest_digest='f' * 64, counts=counts, chunk_count=1, total_bytes=2048))
        return TransferOutcome(ok=approved, role='destination', detail='done' if approved else 'declined',
                               refusal_code=None if approved else 'approval_declined')

    monkeypatch.setattr(transfer_commands, '_interactive_ready', lambda _chrome: True)
    monkeypatch.setattr(transfer_commands, 'load_config', lambda: SimpleNamespace(resources=ResourcesConfig()))
    monkeypatch.setattr(transfer_commands, 'receive_continuity', _receive)
    monkeypatch.setattr(
        'daecore.approval.term.confirm',
        lambda prompt, **_kwargs: prompts.append(prompt) or False,
    )

    assert transfer_commands.cmd_receive(_args()) == exit_codes.FAILED

    out = capsys.readouterr().out
    assert len(prompts) == 1 and 'transfer fingerprint' in prompts[0]
    assert 'eeee eeee' in out
    assert '3 memories (1 the source already owned' in out
    assert 'forget decisions' not in out
