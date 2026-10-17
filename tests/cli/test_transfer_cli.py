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
    assert payload['schema_version'] == 1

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
            'combined_native_duplicates': 1, 'events': 3,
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
            'combined_native_duplicates': 0,
            'events': 4,
        },
        counts={
            'records': 3,
            'converted_records': 2,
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
            'combined_native_duplicates': 0,
            'events': 2,
        },
        counts={
            'records': 2,
            'converted_records': 1,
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
    assert 'dddd dddd' in captured.out
    assert 'becomes ordinary owned memory' in captured.out
    assert 'corpus files are not moved' in captured.out
    assert '\x1b[2J' not in captured.out and '\u202e' not in captured.out
    if '\x1b' in host:
        assert '\\x1b[2J' in captured.out
    if '\u202e' in host:
        assert '\\u202e' in captured.out
