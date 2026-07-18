from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from daecore.cli import exit_codes
from daecore.daemon.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.daemon.maintenance.intent import (
    begin_maintenance_intent,
    maintenance_intent_path,
)
from daecore.daemon.maintenance.manifest import (
    begin_maintenance_manifest,
    maintenance_manifest_path,
)
from daecore.daemon.uninstall_transaction import uninstall_journal_path
from daecore.operations.registry import policy_binding_for

ROOT = Path(__file__).resolve().parents[2]
SESSION_AUTOSTART_HOOK = (
    ROOT
    / 'src'
    / 'daecore'
    / 'setup'
    / 'templates'
    / 'claude-code'
    / 'hooks'
    / 'session'
    / 'session-start-daecore-daemon.js'
)


@pytest.fixture
def active_maintenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    system_home = tmp_path / 'system-home'
    memory_home = tmp_path / 'memory-home'
    monkeypatch.setenv('DAECORE_HOME', str(system_home))
    monkeypatch.setenv('DAECORE_MEMORY_HOME', str(memory_home / 'projects'))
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


def _publish_dormant_intent(operation: str = 'daecore.cli.memory.reclassify.apply'):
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
        'schema_version': 1,
        'transaction_id': 'tampered',
        'plan_hash': plan_hash,
        'phase': 'complete',
        'intent': intent,
        'completed_steps': [],
        'created_at': '2026-07-13T00:00:00+00:00',
        'updated_at': '2026-07-13T00:00:00+00:00',
        'disposition': 'scoped_complete',
        'last_error': None,
    }), encoding='utf-8')


def _write_semantically_inconsistent_scoped_journal() -> None:
    """Write a hash-valid record whose scope contradicts its blast radius."""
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
        'schema_version': 1,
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
    path = uninstall_journal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    intent = {
        'scope': 'all',
        'purge': True,
        'system_removal': True,
        'store_targets': [],
    }
    plan_hash = hashlib.sha256(json.dumps(
        intent,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    ).encode('utf-8')).hexdigest()
    path.write_text(json.dumps({
        'schema_version': 1,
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
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(mcp_launcher.subprocess, 'Popen', _popen_must_not_run)

    decision = mcp_launcher._spawn_daemon_detached('127.0.0.1', 7424)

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
        mcp_launcher,
        '_resolve_daemon_url',
        lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(mcp_launcher, '_tcp_alive', lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        mcp_launcher,
        '_acquire_spawn_lock',
        lambda **_kwargs: pytest.fail(
            'external uninstall refusal must precede the spawn lock',
        ),
    )
    monkeypatch.setattr(mcp_launcher.subprocess, 'Popen', _popen_must_not_run)
    monkeypatch.setattr(mcp_launcher, '_run_in_process_stdio', _popen_must_not_run)

    with pytest.raises(SystemExit) as exc:
        mcp_launcher._route_and_run()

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
    from daecore.daemon.uninstall_transaction import INSTALL_TRANSACTION_ENV_VAR
    from daecore.scripts import mcp_launcher

    rebuilt_home = tmp_path / 'rebuilt-home'
    rebuilt_home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(rebuilt_home))
    monkeypatch.delenv(INSTALL_TRANSACTION_ENV_VAR, raising=False)
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    else:
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'xdg-state'))
    _write_completed_purge_journal()
    monkeypatch.setattr(mcp_launcher, '_daemon_python_executable', lambda: sys.executable)
    spawned: list[dict] = []
    monkeypatch.setattr(
        mcp_launcher.subprocess,
        'Popen',
        lambda _cmd, **kwargs: spawned.append(kwargs),
    )

    decision = mcp_launcher._spawn_daemon_detached(
        '127.0.0.1',
        7424,
        install_transaction_id='completed-purge',
    )

    assert decision is None
    assert len(spawned) == 1
    assert spawned[0]['env'][INSTALL_TRANSACTION_ENV_VAR] == 'completed-purge'
    assert INSTALL_TRANSACTION_ENV_VAR not in os.environ


def test_native_free_relay_refuses_spawn_with_structured_maintenance(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.scripts import mcp_relay

    monkeypatch.setattr(mcp_relay, '_daecore_serve_command', lambda: [sys.executable])
    monkeypatch.setattr(mcp_relay, '_windowless_prefix', lambda value: value)
    monkeypatch.setattr(subprocess, 'Popen', _popen_must_not_run)

    spawned = mcp_relay._maybe_spawn_daemon('127.0.0.1', 7424, 0.01)

    assert spawned is False
    _assert_refusal(capsys.readouterr().err)


def test_native_free_relay_refuses_dormant_durable_intent(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.scripts import mcp_relay

    active_maintenance.release()
    record = _publish_dormant_intent()
    monkeypatch.setattr(mcp_relay, '_daecore_serve_command', lambda: [sys.executable])
    monkeypatch.setattr(mcp_relay, '_windowless_prefix', lambda value: value)
    monkeypatch.setattr(subprocess, 'Popen', _popen_must_not_run)

    assert mcp_relay._maybe_spawn_daemon('127.0.0.1', 7424, 0.01) is False
    payload = _assert_refusal(
        capsys.readouterr().err,
        operation='daecore.cli.memory.reclassify.apply',
    )
    assert payload['correlation_id'] == record.correlation_id


def test_native_free_relay_fails_closed_on_corrupt_durable_intent(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.scripts import mcp_relay

    active_maintenance.release()
    path = maintenance_intent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b'{"schema_version":999}'
    path.write_bytes(raw)
    monkeypatch.setattr(mcp_relay, '_daecore_serve_command', lambda: [sys.executable])
    monkeypatch.setattr(mcp_relay, '_windowless_prefix', lambda value: value)
    monkeypatch.setattr(subprocess, 'Popen', _popen_must_not_run)

    assert mcp_relay._maybe_spawn_daemon('127.0.0.1', 7424, 0.01) is False
    payload = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert payload['kind'] == 'daecore.lifecycle.maintenance'
    assert payload['active'] is True
    assert payload['retryable'] is True
    assert 'maintenance intent' in payload['reason']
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


def test_native_free_relay_fails_closed_on_orphan_manifest(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.scripts import mcp_relay

    active_maintenance.release()
    _publish_orphan_manifest()
    monkeypatch.setattr(mcp_relay, '_daecore_serve_command', lambda: [sys.executable])
    monkeypatch.setattr(mcp_relay, '_windowless_prefix', lambda value: value)
    monkeypatch.setattr(subprocess, 'Popen', _popen_must_not_run)

    assert mcp_relay._maybe_spawn_daemon('127.0.0.1', 7424, 0.01) is False
    payload = _assert_refusal(
        capsys.readouterr().err,
        operation='daecore.cli.store.restore',
    )
    assert 'manifest' in payload['reason']


def test_spawn_guards_return_structured_refusal_for_surrogate_intent(
    active_maintenance,
) -> None:
    from daecore.daemon.spawn_guard import daemon_spawn_refusal
    from daecore.scripts import mcp_relay

    active_maintenance.release()
    _write_surrogate_intent()

    decision = daemon_spawn_refusal()
    native = mcp_relay._native_maintenance_intent_refusal()

    assert decision is not None
    assert decision.active is True
    assert 'intent' in decision.reason
    assert native is not None
    assert native['active'] is True
    assert 'intent' in native['reason']


def test_mode_off_launcher_refuses_dormant_maintenance_before_stdio(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.scripts import mcp_launcher

    active_maintenance.release()
    _publish_dormant_intent()
    monkeypatch.setenv('DAECORE_DAEMON_MODE', 'off')
    monkeypatch.setattr(mcp_launcher, '_run_in_process_stdio', _popen_must_not_run)

    with pytest.raises(SystemExit) as exc:
        mcp_launcher._route_and_run()

    assert exc.value.code == 2
    _assert_refusal(
        capsys.readouterr().err,
        operation='daecore.cli.memory.reclassify.apply',
    )


def test_direct_stdio_refuses_dormant_maintenance_before_boot(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.server import transport

    active_maintenance.release()
    _publish_dormant_intent()
    monkeypatch.setattr(transport, '_common_boot', _popen_must_not_run)

    transport.run_stdio()

    _assert_refusal(
        capsys.readouterr().err,
        operation='daecore.cli.memory.reclassify.apply',
    )


def test_native_free_relay_fails_closed_on_tampered_uninstall_journal(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.scripts import mcp_relay

    _write_invalid_uninstall_journal()
    monkeypatch.setattr(mcp_relay, '_daecore_serve_command', lambda: [sys.executable])
    monkeypatch.setattr(mcp_relay, '_windowless_prefix', lambda value: value)
    monkeypatch.setattr(subprocess, 'Popen', _popen_must_not_run)

    assert mcp_relay._maybe_spawn_daemon('127.0.0.1', 7424, 0.01) is False
    payload = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert payload['kind'] == 'daecore.lifecycle.uninstall-recovery'
    assert payload['status'] == 'failed'
    assert payload['spawn_allowed'] is False


def test_native_free_relay_fails_closed_on_hash_valid_semantic_tamper(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.scripts import mcp_relay

    _write_semantically_inconsistent_scoped_journal()
    monkeypatch.setattr(mcp_relay, '_daecore_serve_command', lambda: [sys.executable])
    monkeypatch.setattr(mcp_relay, '_windowless_prefix', lambda value: value)
    monkeypatch.setattr(subprocess, 'Popen', _popen_must_not_run)

    assert mcp_relay._maybe_spawn_daemon('127.0.0.1', 7424, 0.01) is False
    payload = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert payload['kind'] == 'daecore.lifecycle.uninstall-recovery'
    assert payload['status'] == 'failed'
    assert payload['spawn_allowed'] is False


def test_restart_refuses_maintenance_before_stop_or_spawn(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.cli.restart_commands import cmd_restart
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        '_resolve_daemon_url',
        lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(mcp_launcher, '_read_daemon_health', lambda *_args: None)
    monkeypatch.setattr(
        mcp_launcher,
        '_tcp_alive',
        lambda *_args, **_kwargs: pytest.fail('maintenance must precede daemon stop'),
    )
    monkeypatch.setattr(
        mcp_launcher,
        '_spawn_and_wait_with_backoff',
        lambda *_args: pytest.fail('maintenance must precede daemon spawn'),
    )

    rc = cmd_restart(Namespace())

    assert rc == exit_codes.FAILED
    _assert_refusal(capsys.readouterr().err)


def test_relocate_restart_refuses_before_process_spawn(
    active_maintenance,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.cli import relocate_commands

    monkeypatch.setattr(relocate_commands.subprocess, 'Popen', _popen_must_not_run)

    assert relocate_commands.restart_daemon(tmp_path / 'target') is False
    _assert_refusal(capsys.readouterr().err)


def test_host_align_restart_refuses_before_process_spawn(
    active_maintenance,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.operations import host_align

    monkeypatch.setattr(host_align, '_tcp_alive', lambda *_args, **_kwargs: True)
    monkeypatch.setattr(host_align.subprocess, 'Popen', _popen_must_not_run)

    assert host_align._probe_daemon_restart() is False
    _assert_refusal(capsys.readouterr().err)


@pytest.mark.skipif(
    __import__('shutil').which('node') is None,
    reason='node not on PATH',
)
def test_session_hook_process_defers_spawn_with_structured_maintenance(
    active_maintenance,
    tmp_path: Path,
) -> None:
    from shutil import which

    env = os.environ.copy()
    env['CLAUDE_PROJECT_DIR'] = str(tmp_path)
    env['DAECORE_CLI'] = 'must-not-be-resolved-during-maintenance'
    script = (
        f"const hook = require({json.dumps(str(SESSION_AUTOSTART_HOOK))});"
        "const result = hook.spawnDaemon();"
        "process.stdout.write(JSON.stringify(result));"
    )

    proc = subprocess.run(
        [which('node'), '-e', script],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result['spawned'] is False
    assert result['maintenance']['kind'] == 'daecore.lifecycle.maintenance'
    assert result['maintenance']['mode'] == 'maintenance'
    assert result['maintenance']['operation'] == 'purge'
    assert result['maintenance']['retryable'] is True


@pytest.mark.skipif(
    __import__('shutil').which('node') is None,
    reason='node not on PATH',
)
def test_session_hook_refuses_dormant_durable_intent(
    active_maintenance,
    tmp_path: Path,
) -> None:
    from shutil import which

    active_maintenance.release()
    record = _publish_dormant_intent()
    env = os.environ.copy()
    env['CLAUDE_PROJECT_DIR'] = str(tmp_path)
    env['DAECORE_CLI'] = 'must-not-be-resolved-during-maintenance'
    script = (
        f"const hook = require({json.dumps(str(SESSION_AUTOSTART_HOOK))});"
        "const result = hook.spawnDaemon();"
        "process.stdout.write(JSON.stringify(result));"
    )

    proc = subprocess.run(
        [which('node'), '-e', script],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result['spawned'] is False
    assert result['maintenance']['kind'] == 'daecore.lifecycle.maintenance'
    assert result['maintenance']['operation'] == 'daecore.cli.memory.reclassify.apply'
    assert result['maintenance']['correlation_id'] == record.correlation_id


@pytest.mark.skipif(
    __import__('shutil').which('node') is None,
    reason='node not on PATH',
)
def test_session_hook_fails_closed_on_corrupt_durable_intent(
    active_maintenance,
    tmp_path: Path,
) -> None:
    from shutil import which

    active_maintenance.release()
    path = maintenance_intent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b'{"schema_version":999}'
    path.write_bytes(raw)
    env = os.environ.copy()
    env['CLAUDE_PROJECT_DIR'] = str(tmp_path)
    env['DAECORE_CLI'] = 'must-not-be-resolved-during-maintenance'
    script = (
        f"const hook = require({json.dumps(str(SESSION_AUTOSTART_HOOK))});"
        "const result = hook.spawnDaemon();"
        "process.stdout.write(JSON.stringify(result));"
    )

    proc = subprocess.run(
        [which('node'), '-e', script],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result['spawned'] is False
    assert result['maintenance']['kind'] == 'daecore.lifecycle.maintenance'
    assert result['maintenance']['retryable'] is True
    assert 'maintenance intent' in result['maintenance']['reason']
    assert path.read_bytes() == raw


@pytest.mark.skipif(
    __import__('shutil').which('node') is None,
    reason='node not on PATH',
)
def test_session_hook_fails_closed_on_orphan_manifest(
    active_maintenance,
    tmp_path: Path,
) -> None:
    from shutil import which

    active_maintenance.release()
    _publish_orphan_manifest()
    env = os.environ.copy()
    env['CLAUDE_PROJECT_DIR'] = str(tmp_path)
    env['DAECORE_CLI'] = 'must-not-be-resolved-during-maintenance'
    script = (
        f"const hook = require({json.dumps(str(SESSION_AUTOSTART_HOOK))});"
        "const result = hook.spawnDaemon();"
        "process.stdout.write(JSON.stringify(result));"
    )

    proc = subprocess.run(
        [which('node'), '-e', script],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result['spawned'] is False
    assert result['maintenance']['kind'] == 'daecore.lifecycle.maintenance'
    assert result['maintenance']['operation'] == 'daecore.cli.store.restore'
    assert 'manifest' in result['maintenance']['reason']
    assert maintenance_manifest_path().exists()


@pytest.mark.skipif(
    __import__('shutil').which('node') is None,
    reason='node not on PATH',
)
def test_session_hook_fails_closed_on_tampered_uninstall_journal(
    tmp_path: Path,
) -> None:
    from shutil import which

    _write_invalid_uninstall_journal()
    env = os.environ.copy()
    env['CLAUDE_PROJECT_DIR'] = str(tmp_path)
    env['DAECORE_CLI'] = 'must-not-be-resolved-with-invalid-recovery-state'
    script = (
        f"const hook = require({json.dumps(str(SESSION_AUTOSTART_HOOK))});"
        "const result = hook.spawnDaemon();"
        "process.stdout.write(JSON.stringify(result));"
    )

    proc = subprocess.run(
        [which('node'), '-e', script],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result['spawned'] is False
    assert result['maintenance']['kind'] == 'daecore.lifecycle.uninstall-recovery'
    assert result['maintenance']['status'] == 'failed'
    assert result['maintenance']['spawn_allowed'] is False


@pytest.mark.skipif(
    __import__('shutil').which('node') is None,
    reason='node not on PATH',
)
def test_session_hook_fails_closed_on_hash_valid_semantic_tamper() -> None:
    from shutil import which

    _write_semantically_inconsistent_scoped_journal()
    script = (
        f"const hook = require({json.dumps(str(SESSION_AUTOSTART_HOOK))});"
        "process.stdout.write(JSON.stringify(hook.uninstallRecovery()));"
    )

    proc = subprocess.run(
        [which('node'), '-e', script],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result['kind'] == 'daecore.lifecycle.uninstall-recovery'
    assert result['status'] == 'failed'
    assert result['spawn_allowed'] is False


@pytest.mark.parametrize('operation', ['uninstall', 'purge'])
def test_real_client_relay_and_hook_spawns_defer_during_destructive_window(
    operation: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shutil import which

    system_home = tmp_path / 'system-home'
    memory_home = tmp_path / 'memory-home'
    monkeypatch.setenv('DAECORE_HOME', str(system_home))
    monkeypatch.setenv('DAECORE_MEMORY_HOME', str(memory_home / 'projects'))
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
            'from daecore.scripts import mcp_launcher\n'
            'decision = mcp_launcher._spawn_daemon_detached("127.0.0.1", 7424)\n'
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
            'from daecore.scripts import mcp_relay\n'
            'result = mcp_relay._maybe_spawn_daemon("127.0.0.1", 7424, 0.01)\n'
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
        _assert_refusal(relay.stderr, operation=operation)

        node = which('node')
        if node is not None:
            hook_script = (
                f"const hook = require({json.dumps(str(SESSION_AUTOSTART_HOOK))});"
                "process.stdout.write(JSON.stringify(hook.spawnDaemon()));"
            )
            hook = subprocess.run(
                [node, '-e', hook_script],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            assert hook.returncode == 0, hook.stderr
            hook_result = json.loads(hook.stdout)
            assert hook_result['spawned'] is False
            assert hook_result['maintenance']['operation'] == operation
            assert hook_result['maintenance']['retryable'] is True
    finally:
        owner.lease.release()
