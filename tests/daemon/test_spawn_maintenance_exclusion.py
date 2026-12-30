from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.daemon.maintenance.intent import (
    begin_maintenance_intent,
    maintenance_intent_path,
)
from daecore.daemon.maintenance.manifest import (
    begin_maintenance_manifest,
)
from daecore.daemon.uninstall_transaction import uninstall_journal_path
from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.operations.registry import policy_binding_for
from daecore.server import boot as server_boot
from tests.relay._spawn import capture_spawn_commands

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def active_maintenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    system_home = tmp_path / 'system-home'
    system_home.mkdir()  # an installation: a relay refuses to start where no Daecore folder exists
    monkeypatch.setenv('DAECORE_HOME', str(system_home))
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    else:
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'xdg-state'))
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation='purge',
    )
    assert attempt.lease is not None
    try:
        yield attempt.lease
    finally:
        attempt.lease.release()


def _popen_must_not_run(*_args, **_kwargs):
    raise AssertionError('maintenance refusal must precede process spawn')


def _publish_dormant_intent(operation: str = 'daecore.cli.refresh.offline'):
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    assert attempt.lease is not None
    record = begin_maintenance_intent(lease=attempt.lease)
    attempt.lease.release()
    return record


def _publish_orphan_manifest(operation: str = 'daecore.cli.store.restore'):
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    assert attempt.lease is not None
    intent = begin_maintenance_intent(lease=attempt.lease)
    manifest = begin_maintenance_manifest(
        lease=attempt.lease,
        intent=intent,
        operation_journal_kind='test-journal',
        operation_journal_id='test-operation',
        daemon_was_running=False,
        operation_binding=policy_binding_for(operation),
    )
    maintenance_intent_path().unlink()
    attempt.lease.release()
    return manifest


def _write_surrogate_intent() -> None:
    path = maintenance_intent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'operation': '\ud800',
                'owner_pid': 1,
                'owner_start_identity': '1',
                'correlation_id': '0' * 32,
                'preexisting_user_disabled': False,
                'created_at': '2026-07-17T00:00:00+00:00',
                'intent_hash': '0' * 64,
            },
            ensure_ascii=True,
        ),
        encoding='utf-8',
    )


def _assert_refusal(stderr: str, *, operation: str = 'purge') -> dict:
    payload = json.loads(stderr.strip().splitlines()[-1])
    assert payload['kind'] == 'daecore.lifecycle.maintenance'
    assert payload['active'] is True
    assert payload['mode'] == 'maintenance'
    assert payload['operation'] == operation
    assert payload['retryable'] is True
    return payload


def _assert_unattributed_refusal(stderr: str) -> None:
    payload = json.loads(stderr.strip().splitlines()[-1])
    assert payload['kind'] == 'daecore.lifecycle.maintenance'
    assert payload['active'] is True and payload['retryable'] is True
    assert payload['mode'] is None and payload['operation'] is None
    assert payload['owner_pid'] is None and payload['owner_start_identity'] is None


def _write_invalid_uninstall_journal() -> None:
    path = uninstall_journal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    intent = {
        'scope': 'all',
        'purge': False,
        'system_removal': True,
    }
    plan_hash = hashlib.sha256(json.dumps(
        intent,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    ).encode('utf-8')).hexdigest()
    path.write_text(json.dumps({
        'schema_version': 99,
        'transaction_id': 'tampered',
        'plan_hash': plan_hash,
        'phase': 'complete',
        'intent': intent,
        'completed_steps': [],
        'created_at': '2026-07-13T00:00:00+00:00',
        'updated_at': '2026-07-13T00:00:00+00:00',
        'disposition': 'unknown-terminal',
        'last_error': None,
    }), encoding='utf-8')


def _write_current_journal_with_unknown_intent_fields() -> None:
    """Write a hash-valid current record whose intent carries unknown fields."""
    path = uninstall_journal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    intent = {
        'scope': 'project',
        'purge': False,
        'system_removal': True,
    }
    plan_hash = hashlib.sha256(json.dumps(
        intent,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    ).encode('utf-8')).hexdigest()
    path.write_text(json.dumps({
        'schema_version': 2,
        'transaction_id': 'semantic-tamper',
        'plan_hash': plan_hash,
        'phase': 'committed',
        'intent': intent,
        'completed_steps': [],
        'created_at': '2026-07-13T00:00:00+00:00',
        'updated_at': '2026-07-13T00:00:00+00:00',
        'disposition': 'recovery_required',
        'last_error': None,
    }), encoding='utf-8')


def _write_completed_purge_journal() -> None:
    from daecore.security.key_material import KeyDeletionPlan
    from daecore.setup.uninstall_intent import build_uninstall_intent

    path = uninstall_journal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    system_home = Path(os.environ['DAECORE_HOME']).resolve(strict=False)
    intent = build_uninstall_intent(
        items=[],
        purge=True,
        system_home=system_home,
        home_id=None,
        manifest_version='1.0.0',
        manifest_created_at='2026-07-13T00:00:00+00:00',
        record_count=0,
        key_deletion=KeyDeletionPlan(None, ()).as_dict(),
        store_targets=(),
    )
    plan_hash = hashlib.sha256(json.dumps(
        intent,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    ).encode('utf-8')).hexdigest()
    path.write_text(json.dumps({
        'schema_version': 2,
        'transaction_id': 'completed-purge',
        'plan_hash': plan_hash,
        'phase': 'complete',
        'intent': intent,
        'completed_steps': ['final-state-verified'],
        'created_at': '2026-07-13T00:00:00+00:00',
        'updated_at': '2026-07-13T00:00:01+00:00',
        'disposition': 'purged',
        'last_error': None,
    }), encoding='utf-8')


def test_sdk_launcher_refuses_spawn_with_structured_maintenance(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.daemon import spawning

    monkeypatch.setattr(subprocess, 'Popen', _popen_must_not_run)

    decision = spawning.spawn_detached('127.0.0.1', 7424)

    assert decision is not None
    assert decision.active is True
    _assert_refusal(capsys.readouterr().err)


@pytest.mark.parametrize('daemon_mode', ['auto', 'off'])
def test_sdk_launcher_does_not_recreate_home_after_completed_purge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    daemon_mode: str,
) -> None:
    from daecore.daemon import spawning, trust
    from daecore.relay_support import identity
    from daecore.scripts import mcp_launcher

    removed_home = tmp_path / 'removed-home'
    monkeypatch.setenv('DAECORE_HOME', str(removed_home))
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    else:
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'xdg-state'))
    monkeypatch.setenv('DAECORE_DAEMON_MODE', daemon_mode)
    monkeypatch.setenv('DAECORE_SPAWN_TIMEOUT', '1')
    monkeypatch.setenv('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC', '1')
    _write_completed_purge_journal()
    monkeypatch.setattr(
        trust,
        'resolve_endpoint',
        lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        spawning,
        'spawn_lock',
        lambda **_kwargs: pytest.fail(
            'external uninstall refusal must precede the spawn lock',
        ),
    )
    # Import the server before replacing a dependency used by SDK annotations.
    monkeypatch.setattr('daecore.server.transport.run_stdio', _popen_must_not_run)
    monkeypatch.setattr(subprocess, 'Popen', _popen_must_not_run)

    with pytest.raises(SystemExit) as exc:
        mcp_launcher.main()

    assert exc.value.code == 2
    assert not removed_home.exists()
    stderr = capsys.readouterr().err
    payload_lines = [
        json.loads(line)
        for line in stderr.splitlines()
        if line.startswith('{')
    ]
    assert payload_lines[-1]['kind'] == 'daecore.lifecycle.uninstall-recovery'
    assert payload_lines[-1]['spawn_allowed'] is False
    assert 'failed to bind' not in stderr


def test_sdk_launcher_scopes_completed_uninstall_bypass_to_approved_install_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.daemon import spawning
    from daecore.daemon.uninstall_barrier import INSTALL_TRANSACTION_ENV_VAR
    from daecore.relay_support import spawn_tracking

    rebuilt_home = tmp_path / 'rebuilt-home'
    rebuilt_home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(rebuilt_home))
    monkeypatch.delenv(INSTALL_TRANSACTION_ENV_VAR, raising=False)
    monkeypatch.delenv(spawn_tracking.SPAWN_OUTCOME_ENV, raising=False)
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    else:
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'xdg-state'))
    _write_completed_purge_journal()
    monkeypatch.setattr(
        spawning, 'daemon_interpreter', lambda: spawning.DaemonInterpreter(sys.executable),
    )
    monkeypatch.setattr(
        'daecore.relay_support.spawn_launch._windows_process_in_job', lambda: False,
    )
    spawned: list[dict] = []
    child = SimpleNamespace(pid=12345, poll=lambda: None)
    monkeypatch.setattr(
        subprocess,
        'Popen',
        lambda _cmd, **kwargs: spawned.append(kwargs) or child,
    )

    decision = spawning.spawn_detached(
        '127.0.0.1',
        7424,
        install_transaction_id='completed-purge',
    )

    assert isinstance(decision, spawn_tracking.DaemonSpawnAttempt)
    try:
        assert decision.process is child
        assert len(spawned) == 1
        child_env = spawned[0]['env']
        assert child_env[INSTALL_TRANSACTION_ENV_VAR] == 'completed-purge'
        assert child_env[spawn_tracking.SPAWN_OUTCOME_ENV] == str(decision.path)
        assert decision.path.parent == rebuilt_home / 'relay'
        reservation = json.loads(decision.path.read_text(encoding='utf-8'))
        assert reservation['attempt'] == decision.identity
        assert reservation['outcome'] == 'pending'
        assert spawn_tracking.spawn_wait_disposition(decision) == 'wait'
        assert INSTALL_TRANSACTION_ENV_VAR not in os.environ
        assert spawn_tracking.SPAWN_OUTCOME_ENV not in os.environ
    finally:
        decision.close()
    assert not decision.path.exists()


def test_native_free_relay_refuses_spawn_with_structured_maintenance(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.relay_support import startup

    monkeypatch.setattr(subprocess, 'Popen', _popen_must_not_run)

    spawned = startup.maybe_spawn_daemon('127.0.0.1', 7424, 0.01)

    assert spawned is False
    _assert_unattributed_refusal(capsys.readouterr().err)


def test_native_free_relay_delegates_dormant_intent_to_package_recovery(
    active_maintenance, monkeypatch,
) -> None:
    from daecore.relay_support import start_barriers

    active_maintenance.release()
    record = _publish_dormant_intent()
    payload = start_barriers._native_maintenance_artifact_refusal()

    assert payload is not None
    assert payload['correlation_id'] == record.correlation_id
    commands = capture_spawn_commands()
    assert len(commands) == 1 and commands[0][-5:] == ['serve', '--host', '127.0.0.1', '--port', '1']


def test_native_free_relay_delegates_corrupt_intent_without_rewriting_it(
    active_maintenance, monkeypatch,
) -> None:
    from daecore.relay_support import start_barriers

    active_maintenance.release()
    path = maintenance_intent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b'{"schema_version":999}'
    path.write_bytes(raw)
    payload = start_barriers._native_maintenance_artifact_refusal()

    assert payload is not None
    assert payload['kind'] == 'daecore.lifecycle.maintenance'
    assert payload['active'] is True
    assert payload['retryable'] is True
    assert 'maintenance intent' in payload['reason']
    commands = capture_spawn_commands()
    assert len(commands) == 1 and commands[0][-5:] == ['serve', '--host', '127.0.0.1', '--port', '1']
    assert path.read_bytes() == raw


def test_python_spawn_guard_fails_closed_on_orphan_manifest(
    active_maintenance,
) -> None:
    from daecore.daemon.spawn_guard import daemon_spawn_refusal

    active_maintenance.release()
    _publish_orphan_manifest()

    decision = daemon_spawn_refusal()

    assert decision is not None
    assert decision.active is True
    assert decision.operation == 'daecore.cli.store.restore'
    assert 'manifest' in decision.reason


def test_package_spawn_refusal_keeps_the_owner_recovery_action(
    active_maintenance,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.daemon.spawn_guard import (
        maintenance_artifact_spawn_refusal,
        render_daemon_spawn_refusal,
    )

    active_maintenance.release()
    _publish_dormant_intent('daecore.cli.refresh.offline')
    decision = maintenance_artifact_spawn_refusal()
    assert decision is not None

    render_daemon_spawn_refusal(decision)

    payload = json.loads(capsys.readouterr().err)
    assert payload['action'] == 'Run `daecore refresh --all`.'


def test_native_free_relay_delegates_orphan_manifest_to_package_recovery(
    active_maintenance, monkeypatch,
) -> None:
    from daecore.relay_support import start_barriers

    active_maintenance.release()
    _publish_orphan_manifest()
    payload = start_barriers._native_maintenance_artifact_refusal()

    assert payload is not None
    assert payload['operation'] == 'daecore.cli.store.restore'
    assert 'manifest' in payload['reason']
    commands = capture_spawn_commands()
    assert len(commands) == 1 and commands[0][-5:] == ['serve', '--host', '127.0.0.1', '--port', '1']


def test_spawn_guards_return_structured_refusal_for_surrogate_intent(
    active_maintenance,
) -> None:
    from daecore.daemon.spawn_guard import daemon_spawn_refusal
    from daecore.relay_support import start_barriers

    active_maintenance.release()
    _write_surrogate_intent()

    decision = daemon_spawn_refusal()
    native = start_barriers._native_maintenance_intent_refusal()

    assert decision is not None
    assert decision.active is True
    assert 'intent' in decision.reason
    assert native is not None
    assert native['active'] is True
    assert 'intent' in native['reason']


def test_mode_off_launcher_recovers_dormant_intent_before_stdio(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.daemon.maintenance.intent import read_maintenance_intent
    from daecore.scripts import mcp_launcher

    active_maintenance.release()
    _publish_dormant_intent()
    monkeypatch.setenv('DAECORE_DAEMON_MODE', 'off')
    calls = []
    monkeypatch.setattr('daecore.server.transport.run_stdio', lambda: calls.append('stdio'))

    mcp_launcher.main()

    assert calls == ['stdio']
    assert read_maintenance_intent() is None


def test_direct_stdio_refuses_dormant_maintenance_before_boot(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.server import transport

    active_maintenance.release()
    _publish_dormant_intent()
    monkeypatch.setattr(server_boot, 'common_boot', _popen_must_not_run)

    transport.run_stdio()

    _assert_refusal(
        capsys.readouterr().err,
        operation='daecore.cli.refresh.offline',
    )


def test_native_free_relay_fails_closed_on_tampered_uninstall_journal(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.relay_support import startup

    _write_invalid_uninstall_journal()
    monkeypatch.setattr(subprocess, 'Popen', _popen_must_not_run)

    assert startup.maybe_spawn_daemon('127.0.0.1', 7424, 0.01) is False
    payload = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert payload['kind'] == 'daecore.lifecycle.uninstall-recovery'
    assert payload['status'] == 'failed'
    assert payload['spawn_allowed'] is False


def test_native_free_relay_fails_closed_on_hash_valid_semantic_tamper(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.relay_support import startup

    _write_current_journal_with_unknown_intent_fields()
    monkeypatch.setattr(subprocess, 'Popen', _popen_must_not_run)

    assert startup.maybe_spawn_daemon('127.0.0.1', 7424, 0.01) is False
    payload = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert payload['kind'] == 'daecore.lifecycle.uninstall-recovery'
    assert payload['status'] == 'failed'
    assert payload['spawn_allowed'] is False


@pytest.mark.parametrize(
    ('schema_version', 'scope', 'phase', 'disposition'),
    [
        (99, None, 'complete', 'uninstalled'),
        (2, 'project', 'complete', 'uninstalled'),
        (2, None, 'complete', 'unknown-terminal'),
        (2, None, 'complete', 'uninstalled'),
        (2, None, 'complete', 'rolled_back'),
        (2, None, 'prepared', 'staged'),
        (2, None, 'committed', 'recovery_required'),
    ],
)
def test_the_relay_and_the_daemon_read_one_journal_the_same_way(
    schema_version: int,
    scope: str | None,
    phase: str,
    disposition: str,
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    """Two readers of one file must never disagree about it.

    The relay decides whether to spawn; the daemon then parses the same
    journal itself. If the relay is the more permissive of the two, it starts
    a daemon that refuses to read its own lifecycle state -- a startup that
    fails after the process exists rather than before it. Nothing about their
    shared shape catches that, so the agreement is asserted directly.
    """
    from daecore.daemon.uninstall_barrier import inspect_uninstall_transaction
    from daecore.daemon.uninstall_transaction import TransactionIntegrityError
    from daecore.setup.uninstall_intent import build_uninstall_intent

    system_home = tmp_path / 'system-home'
    system_home.mkdir()
    intent: dict[str, object] = build_uninstall_intent(
        items=[],
        purge=False,
        system_home=system_home,
        home_id=None,
        manifest_version='1.0.0',
        manifest_created_at='2026-07-13T00:00:00+00:00',
        record_count=0,
        bundle_proof={
            'home': str(system_home.resolve(strict=False)),
            'home_id': None,
            'provider': None,
            'stores': [],
            'erasure_present': False,
            'erasure_marker_count': 0,
            'record_count': 0,
        },
    )
    if scope is not None:
        intent['scope'] = scope
    plan_hash = hashlib.sha256(json.dumps(
        intent, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
    ).encode('utf-8')).hexdigest()
    path = uninstall_journal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        'schema_version': schema_version,
        'transaction_id': 'mirror-probe',
        'plan_hash': plan_hash,
        'phase': phase,
        'intent': intent,
        'completed_steps': [],
        'created_at': '2026-07-13T00:00:00+00:00',
        'updated_at': '2026-07-13T00:00:00+00:00',
        'disposition': disposition,
    }), encoding='utf-8')

    commands = capture_spawn_commands()
    kinds = [json.loads(line).get('kind') for line in capsys.readouterr().err.splitlines() if line.startswith('{')]
    relay_refused = kinds == ['daecore.lifecycle.uninstall-recovery']
    # The relay reads the journal before anything else and otherwise spawns, so
    # a journal refusal alone or one spawn shows that its own reader decided.
    assert (relay_refused, len(commands)) in ((True, 0), (False, 1)), (kinds, commands)
    try:
        daemon_refused = not inspect_uninstall_transaction().spawn_allowed
    except TransactionIntegrityError:
        daemon_refused = True

    assert relay_refused == daemon_refused, (
        f'relay refused={relay_refused}, daemon refused={daemon_refused} '
        f'for schema={schema_version} scope={scope!r} phase={phase!r} '
        f'disposition={disposition!r}'
    )


def test_restart_refuses_maintenance_before_stop_or_spawn(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.cli.commands.restart import cmd_restart
    from daecore.daemon import spawning, trust
    from daecore.relay_support import identity

    monkeypatch.setattr(
        trust,
        'resolve_endpoint',
        lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(trust, 'daemon_health', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        identity,
        'tcp_alive',
        lambda *_args, **_kwargs: pytest.fail('maintenance must precede daemon stop'),
    )
    monkeypatch.setattr(
        spawning,
        'spawn_and_wait',
        lambda *_args: pytest.fail('maintenance must precede daemon spawn'),
    )

    rc = cmd_restart(Namespace())

    assert rc == exit_codes.FAILED
    # A person reads this, so it is one row and no record for a program.
    [row] = capsys.readouterr().err.splitlines()
    assert row.strip().startswith('✗ Daecore cannot start now — Daecore is busy with maintenance')


def test_relocate_restart_refuses_before_process_spawn(
    active_maintenance,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.daemon.relocation import coordinator

    monkeypatch.setattr(subprocess, 'Popen', _popen_must_not_run)

    # A restart after a completed move targets the home the daemon now serves;
    # the relocation result reports the refused restart.
    assert coordinator.restart_daemon(tmp_path / 'system-home') is False


@pytest.mark.parametrize('operation', ['uninstall', 'purge'])
def test_real_client_relay_and_launcher_spawns_defer_during_destructive_window(
    operation: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system_home = tmp_path / 'system-home'
    system_home.mkdir()  # an installation: a relay refuses to start where no Daecore folder exists
    monkeypatch.setenv('DAECORE_HOME', str(system_home))
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    else:
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'xdg-state'))
    owner = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    assert owner.lease is not None
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src')
    env['CLAUDE_PROJECT_DIR'] = str(tmp_path)
    env['DAECORE_CLI'] = 'must-not-be-resolved-during-maintenance'
    try:
        client_script = (
            'import json\n'
            'from daecore.daemon import spawning\n'
            'decision = spawning.spawn_detached("127.0.0.1", 7424)\n'
            'print(json.dumps(decision.as_dict()))\n'
        )
        client = subprocess.run(
            [sys.executable, '-c', client_script],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert client.returncode == 0, client.stderr
        client_result = json.loads(client.stdout)
        assert client_result['operation'] == operation
        _assert_refusal(client.stderr, operation=operation)

        relay_script = (
            'from daecore.relay_support import startup\n'
            'result = startup.maybe_spawn_daemon("127.0.0.1", 7424, 0.01)\n'
            'print("deferred" if result is False else "spawned")\n'
        )
        relay = subprocess.run(
            [sys.executable, '-c', relay_script],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert relay.returncode == 0, relay.stderr
        assert relay.stdout.strip() == 'deferred'
        _assert_unattributed_refusal(relay.stderr)

    finally:
        owner.lease.release()
