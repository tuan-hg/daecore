"""Status resolves one request-local workspace without changing state."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from _daecore_entry import NOT_SET_UP
from daecore.status.snapshot import build_status_snapshot
from daecore.workspace.registry import WorkspaceEntry
from tests._helpers.access import grant_others_write
from tests._helpers.workspace_registry import register_workspace


def _tree_digest(root: Path) -> tuple[tuple[str, str], ...]:
    if not root.exists():
        return ()
    return tuple(
        (str(path.relative_to(root)), hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(root.rglob("*"))
        if path.is_file()
    )


def _bound_owners(monkeypatch) -> None:
    monkeypatch.setattr(
        "daecore.daemon.status.build_snapshot",
        lambda: {
            "alive": False,
            "maintenance": {
                "active": False,
                "integrity": "ok",
                "operation": None,
                "phase": "open",
                "recovery_required": False,
                "action": None,
            },
        },
    )
    monkeypatch.setattr(
        "daecore.retrieval.resource_posture.read_daemon_residency_skip",
        lambda _scope: None,
    )
    monkeypatch.setattr(
        "daecore.inference.model_status.serving_summary",
        lambda: (_ for _ in ()).throw(RuntimeError("models unavailable")),
    )


def test_status_uses_the_deepest_registered_workspace_and_writes_nothing(
    tmp_path,
    monkeypatch,
) -> None:
    home = tmp_path / "home"
    parent = tmp_path / "repo"
    child = parent / "docs"
    requested = child / "src"
    requested.mkdir(parents=True)
    monkeypatch.setenv("DAECORE_HOME", str(home))
    register_workspace(
        WorkspaceEntry(
            workspace_id="ws-parent",
            display_name="parent",
            root_path=str(parent),
        )
    )
    register_workspace(
        WorkspaceEntry(
            workspace_id="ws-child",
            display_name="child",
            root_path=str(child),
        )
    )
    _bound_owners(monkeypatch)
    before = _tree_digest(home)

    snapshot = build_status_snapshot(requested_root=requested)

    assert snapshot.workspace.workspace_id == "ws-child"
    assert snapshot.workspace.name == "child"
    assert snapshot.workspace.root == str(child.resolve())
    assert snapshot.workspace.requested_root == str(requested.resolve())
    assert _tree_digest(home) == before


@pytest.mark.parametrize('uninstalled', [False, True])
def test_status_reads_the_uninstall_block_without_changing_it(tmp_path, monkeypatch, uninstalled) -> None:
    from daecore.daemon.uninstall_transaction import (
        commit_uninstall_transaction,
        complete_uninstall_transaction,
        read_uninstall_transaction,
    )
    from tests.setup.test_install_liveness import staged_uninstall

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    _bound_owners(monkeypatch)
    if uninstalled:
        record = staged_uninstall()
        commit_uninstall_transaction(record)
        complete_uninstall_transaction(record.transaction_id, disposition="uninstalled")
    before = read_uninstall_transaction()

    snapshot = build_status_snapshot(requested_root=tmp_path)

    assert snapshot.startup_block == ({
        "status": "uninstalled",
        "detail": "Daecore is uninstalled; run `daecore setup` to install it again.",
    } if uninstalled else None)
    assert read_uninstall_transaction() == before


def test_status_names_registry_failure_without_inventing_a_workspace(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry_cached",
        lambda: (_ for _ in ()).throw(ValueError("registry_version 99")),
    )
    _bound_owners(monkeypatch)

    snapshot = build_status_snapshot(requested_root=tmp_path)

    assert snapshot.workspace.workspace_id is None
    assert snapshot.workspace.root is None
    assert "workspace_registry_unreadable" in snapshot.degradation


@pytest.mark.parametrize('both', [False, True])
def test_status_shows_the_registry_rename_instead_of_an_empty_installation(tmp_path, monkeypatch, capsys, both):
    from daecore.cli.commands.status.command import cmd_status

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    (tmp_path / 'config.toml').write_bytes(b'registry_version = 3\n')
    if both:
        (tmp_path / 'workspaces.toml').write_bytes(b'registry_version = 3\n')
    _bound_owners(monkeypatch)

    cmd_status(SimpleNamespace(json=False, verbose=False, watch=False))

    rendered = capsys.readouterr().out
    assert f'rename {tmp_path / "config.toml"} to workspaces.toml with the daemon stopped' in rendered
    assert 'workspace total unavailable' in rendered


def test_status_exposes_failed_background_work_without_mutating_it(
    tmp_path, monkeypatch, capsys, daemon_scheduler_authority,
) -> None:
    from argparse import Namespace

    from daecore.cli.commands.status.command import cmd_status
    from daecore.daemon.scheduler import Scheduler

    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    _bound_owners(monkeypatch)

    def fail():
        raise OSError('private input detail')

    scheduler = Scheduler(home / 'scheduler_state.json')
    scheduler.register('artifact_prune', 86400, fail)
    scheduler.replay_overdue(now=100000)
    before = _tree_digest(home)
    snapshot = build_status_snapshot(requested_root=tmp_path)
    assert 'background_tasks_failed' in snapshot.degradation
    expected = {'artifact_prune': {'failed_at': 100000, 'retry_at': 100300, 'error_type': 'OSError'}}
    assert snapshot.background_tasks['failed_tasks'] == expected
    assert cmd_status(Namespace(json=True)) == 0
    payload = json.loads(capsys.readouterr().out)
    # The snapshot keeps epoch seconds for retry scheduling; the JSON shows them as times.
    assert payload['background_tasks']['failed_tasks'] == {'artifact_prune': {
        'failed_at': '1970-01-02T03:46:40+00:00', 'retry_at': '1970-01-02T03:51:40+00:00', 'error_type': 'OSError'}}
    assert 'private input detail' not in json.dumps(payload)
    assert cmd_status(Namespace(json=False)) == 0
    output = capsys.readouterr().out
    assert 'artifact prune' in output and 'automatic retry planned' in output
    assert '--apply' not in output
    assert _tree_digest(home) == before


@pytest.mark.parametrize('payload', [
    '{damaged record',
    '[' * 12000 + ']' * 12000,
    '{"version":1,"tasks":{"task":' + '1' * 400 + '}}',
], ids=['truncated', 'nested', 'large_integer'])
def test_unreadable_task_status_is_not_reported_as_no_failures(tmp_path, monkeypatch, payload):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    _bound_owners(monkeypatch)
    path = home / 'scheduler_state.json'
    path.write_text(payload)
    before = _tree_digest(home)
    snapshot = build_status_snapshot(requested_root=tmp_path)
    assert snapshot.background_tasks['state'] == 'unreadable'
    assert 'background_task_status_unreadable' in snapshot.degradation
    assert _tree_digest(home) == before


def test_status_surfaces_daemon_and_index_observation_failures(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    _bound_owners(monkeypatch)
    monkeypatch.setattr(
        "daecore.daemon.status.build_snapshot",
        lambda: {
            "alive": False,
            "health_error": "daemon_identity_mismatch",
            "maintenance": {
                "active": False,
                "integrity": "ok",
                "operation": None,
                "phase": "open",
                "recovery_required": False,
                "action": None,
            },
        },
    )
    from daecore.storage.index.pointer import pointer_path

    pointer = pointer_path(tmp_path / 'home' / 'index.db')
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text('{"schema":999}', encoding='utf-8')

    snapshot = build_status_snapshot(requested_root=tmp_path)

    assert "daemon_identity_mismatch" in snapshot.degradation
    assert "index_generation_unreadable" in snapshot.degradation


@pytest.mark.parametrize(
    ("readiness", "models_warm", "recall_ready"),
    [
        ({"phase": "ready", "posture": "model-free"}, False, True),
        # A reply without the readiness block is unknown, never inferred.
        (None, True, None),
    ],
)
def test_status_takes_recall_readiness_only_from_the_readiness_block(
    tmp_path,
    monkeypatch,
    readiness,
    models_warm,
    recall_ready,
) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    _bound_owners(monkeypatch)
    monkeypatch.setattr(
        "daecore.daemon.status.build_snapshot",
        lambda: {
            "alive": True,
            "host": "127.0.0.1",
            "port": 7424,
            "models_warm": models_warm,
            "readiness": readiness,
            "maintenance": {
                "active": False,
                "integrity": "ok",
                "operation": None,
                "phase": "open",
                "recovery_required": False,
                "action": None,
            },
        },
    )

    snapshot = build_status_snapshot(requested_root=tmp_path)

    assert snapshot.daemon.recall_ready is recall_ready


def test_status_surfaces_unreadable_disable_state_and_deferred_rebuild(
    tmp_path,
    monkeypatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DAECORE_HOME", str(home))
    _bound_owners(monkeypatch)
    monkeypatch.setattr(
        "daecore.enablement.status",
        lambda **_kwargs: SimpleNamespace(
            daecore_home=home,
            user_disabled=False,
            project_disabled=None,
            user_sentinel_state="indeterminate",
            project_sentinel_state=None,
            memory_store_present=False,
        ),
    )
    monkeypatch.setattr(
        "daecore.retrieval.resource_posture.read_daemon_residency_skip",
        lambda _scope: {"reason": "rebuild pending"},
    )

    snapshot = build_status_snapshot(requested_root=tmp_path)

    assert "user_disable_state_unreadable" in snapshot.degradation
    assert "index_rebuild_deferred" in snapshot.degradation


def test_status_surfaces_a_broken_managed_runtime_pointer(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.daemon.runtime import RuntimeState

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    _bound_owners(monkeypatch)
    monkeypatch.setattr(
        "daecore.daemon.runtime.health",
        lambda: SimpleNamespace(state=RuntimeState.BROKEN, rollback_error=None),
    )

    snapshot = build_status_snapshot(requested_root=tmp_path)

    assert snapshot.runtime.state == "broken"
    assert snapshot.runtime.repair_needed is True
    assert "runtime_pointer_broken" in snapshot.degradation


def test_status_reports_rollback_damage_without_repairing_the_marker(
    tmp_path, monkeypatch, capsys,
) -> None:
    from argparse import Namespace

    from daecore.cli.commands.status.command import cmd_status

    home = tmp_path / "home"
    monkeypatch.setenv("DAECORE_HOME", str(home))
    _bound_owners(monkeypatch)
    marker = home / "runtime" / "current.rollback"
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b"")
    before = _tree_digest(home)

    snapshot = build_status_snapshot(requested_root=tmp_path)

    assert snapshot.runtime.rollback_error == "rollback marker is empty"
    assert "runtime_rollback_unreadable" in snapshot.degradation
    assert "runtime_pointer_broken" not in snapshot.degradation
    assert cmd_status(Namespace(json=False)) == 0
    output = capsys.readouterr().out
    assert 'rollback marker is empty' in output and 'model cleanup paused' in output
    assert _tree_digest(home) == before


def _isolate_dispatch_control(tmp_path: Path, monkeypatch) -> Path:
    home = tmp_path / "home"
    monkeypatch.setenv("DAECORE_HOME", str(home))
    if sys.platform == "win32":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    else:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    return home


def test_status_dispatch_creates_no_product_state(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    import daecore.cli.dispatch as cli_dispatch

    home = _isolate_dispatch_control(tmp_path, monkeypatch)
    _bound_owners(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["daecore", "status", "--json"])

    assert cli_dispatch._dispatch() == 0

    assert _tree_digest(home) == ()
    output = capsys.readouterr().out
    assert "daemon_events.jsonl" not in output
    assert json.loads(output)['degradation'][0] == 'not_set_up'


@pytest.mark.parametrize(('settings', 'error', 'ignored'), [
    ('[old_table]\nvalue = 1\n', None, ['old_table']),
    ('[daemon]\nkeep_runing = true\n', 'did you mean daemon.keep_running?', []),
    ('[setup.daemon]\nport = 0\n', 'setup.daemon.port must be from 1 to 65535 (got 0)', []),
])
def test_status_reports_the_settings_file_as_every_reader_sees_it(
    tmp_path, monkeypatch, capsys, settings, error, ignored,
) -> None:
    import daecore.cli.dispatch as cli_dispatch

    home = _isolate_dispatch_control(tmp_path, monkeypatch)
    _bound_owners(monkeypatch)
    home.mkdir()
    (home / 'daecore.toml').write_text('schema_version = 2\n' + settings, encoding='utf-8')

    from daecore import exit_codes

    monkeypatch.setattr(sys, "argv", ["daecore", "status", "--json"])
    # Memory totals need the settings, so an invalid file leaves them out.
    assert cli_dispatch._dispatch() == (exit_codes.OK if error is None else exit_codes.PARTIAL)

    payload = json.loads(capsys.readouterr().out)
    assert payload['settings']['unknown_keys'] == ignored
    if error is None:
        assert payload['settings']['error'] is None
        assert 'settings_invalid' not in payload['degradation']
    else:
        assert payload['settings']['error'].endswith(error)
        assert 'settings_invalid' in payload['degradation']


def test_an_unsafe_home_is_explained_without_raw_logging_notes(tmp_path, monkeypatch, capsys) -> None:
    """Control writes refuse a home other accounts can change; both commands say so plainly."""
    import daecore.cli.dispatch as cli_dispatch
    from daecore.config import packaged_authority_template_bytes

    home = _isolate_dispatch_control(tmp_path, monkeypatch)
    _bound_owners(monkeypatch)
    home.mkdir()
    (home / 'daecore.toml').write_bytes(packaged_authority_template_bytes())
    grant_others_write(home)

    monkeypatch.setattr(sys, "argv", ["daecore", "status", "--json"])
    assert cli_dispatch._dispatch() == 0
    assert 'home_unsafe' in json.loads(capsys.readouterr().out)['degradation']

    monkeypatch.setattr(sys, "argv", ["daecore", "doctor", "--json"])
    assert cli_dispatch._dispatch() == 1
    captured = capsys.readouterr()
    checks = [check for area in json.loads(captured.out)['areas'] for check in area['checks']]
    assert 'home_unsafe' in {check['reason_code'] for check in checks}
    assert 'event_log' not in captured.err


@pytest.mark.parametrize('initiator', ['cli', 'scheduler'])
def test_a_refusal_trace_keeps_raw_logging_notes_out_of_command_output(tmp_path, monkeypatch, capsys, initiator) -> None:
    """A refused command reports the refusal itself; only a daemon-side trace leaves a logging note."""
    from daecore.operations.contract import Initiator
    from daecore.operations.errors import OperationRefusal
    from daecore.operations.trace import emit_operation_refusal

    home = _isolate_dispatch_control(tmp_path, monkeypatch)
    home.mkdir()
    grant_others_write(home)
    refusal = OperationRefusal(
        code='maintenance_active', requested_operation='daecore.cli.doctor', blocked_by=None, posture='read',
        retryable=True, retry_after_class=None, recovery_action=None, correlation_id=None, reason='test refusal',
    )

    emit_operation_refusal(refusal, initiator=Initiator(initiator))
    assert ('event_log' in capsys.readouterr().err) is (initiator != 'cli')


@pytest.mark.parametrize('command', ['daecore.cli.remember', 'daecore.cli.serve'])
def test_internal_work_a_command_starts_keeps_raw_logging_notes_out_of_its_output(
    tmp_path, monkeypatch, capsys, command,
) -> None:
    """A command reports its own state, internal work included; the daemon's notes reach its log."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    home = _isolate_dispatch_control(tmp_path, monkeypatch)
    home.mkdir()
    grant_others_write(home)

    with operation_scope(command, initiator=Initiator.CLI):
        with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
            pass
    assert ('event_log' in capsys.readouterr().err) is (command == 'daecore.cli.serve')


def test_a_home_the_custody_walk_cannot_open_is_reported_unsafe(tmp_path, monkeypatch, capsys) -> None:
    """Another owner's private home or a denied listing refuses every control write; status says so."""
    import daecore.cli.dispatch as cli_dispatch
    from daecore import private_files
    from daecore.config import packaged_authority_template_bytes

    home = _isolate_dispatch_control(tmp_path, monkeypatch)
    _bound_owners(monkeypatch)
    home.mkdir()
    (home / 'daecore.toml').write_bytes(packaged_authority_template_bytes())
    walk = private_files.control_directory

    def unopenable(path, **kwargs):
        if Path(path) == home:
            raise PermissionError(13, 'Permission denied', str(path))
        return walk(path, **kwargs)

    monkeypatch.setattr(private_files, 'control_directory', unopenable)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'status', '--json'])
    cli_dispatch._dispatch()
    assert 'home_unsafe' in json.loads(capsys.readouterr().out)['degradation']


def test_status_names_the_unsafe_home_and_its_one_fix(tmp_path, monkeypatch, capsys) -> None:
    """A home only other accounts' access makes unsafe names the folder and setup."""
    import daecore.cli.dispatch as cli_dispatch
    from daecore.config import packaged_authority_template_bytes
    from daecore.private_files import control_refusal, custody_refusal

    home = _isolate_dispatch_control(tmp_path, monkeypatch)
    _bound_owners(monkeypatch)
    home.mkdir()
    (home / 'daecore.toml').write_bytes(packaged_authority_template_bytes())
    grant_others_write(home)

    monkeypatch.setattr(sys, 'argv', ['daecore', 'status'])
    cli_dispatch._dispatch()
    out = capsys.readouterr().out
    problem, _remedy = custody_refusal(control_refusal(home))
    assert problem in out
    assert str(home) in out
    assert 'fix: daecore setup' in out


def test_status_names_an_unsafe_home_before_setup_as_well(tmp_path, monkeypatch, capsys) -> None:
    import daecore.cli.dispatch as cli_dispatch
    from daecore.private_files import control_refusal, custody_refusal

    home = _isolate_dispatch_control(tmp_path, monkeypatch)
    _bound_owners(monkeypatch)
    home.mkdir()
    grant_others_write(home)

    monkeypatch.setattr(sys, 'argv', ['daecore', 'status'])
    cli_dispatch._dispatch()
    out = capsys.readouterr().out
    problem, _remedy = custody_refusal(control_refusal(home))
    assert problem in out and str(home) in out
    assert NOT_SET_UP in out


@pytest.mark.parametrize(('kind', 'reason'), [
    ('write', 'home_unsafe'),
    ('owner', 'home_foreign_owner'),
    ('linked', 'home_linked'),
    ('ancestor', 'home_ancestor_unsafe'),
    ('unopenable', 'home_unopenable'),
])
def test_doctor_names_each_way_the_home_refuses_control_writes(
    tmp_path, monkeypatch, capsys, kind, reason,
) -> None:
    import daecore.cli.dispatch as cli_dispatch
    from daecore import private_files
    from daecore.config import packaged_authority_template_bytes
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason

    home = _isolate_dispatch_control(tmp_path, monkeypatch)
    _bound_owners(monkeypatch)
    home.mkdir()
    (home / 'daecore.toml').write_bytes(packaged_authority_template_bytes())
    walk = private_files.control_directory

    def refusing(path, **kwargs):
        if Path(path) == home:
            if kind == 'unopenable':
                raise PermissionError(13, 'Permission denied', str(path))
            raise private_files.ControlCustodyError('refused', path, kind)
        return walk(path, **kwargs)

    monkeypatch.setattr(private_files, 'control_directory', refusing)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'doctor', '--json'])
    cli_dispatch._dispatch()
    checks = [check for area in json.loads(capsys.readouterr().out)['areas'] for check in area['checks']]
    assert reason in {check['reason_code'] for check in checks}
    assert action_for_reason(reason) is not None
    # Its own sentence, not the fallback built from the code.
    assert message_for_reason(reason) != reason.replace('_', ' ').capitalize() + '.'


def test_status_and_doctor_name_setup_before_anything_is_set_up(tmp_path, monkeypatch, capsys) -> None:
    """Before setup, both commands name the one prerequisite instead of symptoms."""
    import daecore.cli.dispatch as cli_dispatch

    _isolate_dispatch_control(tmp_path, monkeypatch)
    _bound_owners(monkeypatch)
    monkeypatch.setattr('daecore.doctor.session.run_doctor',
                        lambda **_kwargs: pytest.fail('no check runs before setup'))
    monkeypatch.setattr(sys, "argv", ["daecore", "status"])
    assert cli_dispatch._dispatch() == 0
    status = capsys.readouterr().out
    assert NOT_SET_UP in status
    assert 'daecore setup' in status and 'daecore doctor' not in status

    monkeypatch.setattr(sys, "argv", ["daecore", "doctor"])
    assert cli_dispatch._dispatch() == 1
    doctor = capsys.readouterr().out
    assert NOT_SET_UP in doctor
    assert 'fix: daecore setup' in doctor


def test_full_doctor_dispatch_does_not_provision_missing_authorities(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    import daecore.cli.dispatch as cli_dispatch

    home = _isolate_dispatch_control(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["daecore", "doctor", "--json"])

    assert cli_dispatch._dispatch() == 1


    # Full Doctor records operation custody, unlike the retired cached report.
    # Missing configuration, keys and encrypted authorities stay missing.
    # The command record status reads sits beside the daemon log.
    assert {name for name, _digest in _tree_digest(home)} == {
        '.daemon_events.jsonl.lock', 'daemon_events.jsonl', '.command-history.jsonl.lock', 'command-history.jsonl',
    }
    events = [json.loads(line) for line in (home / 'daemon_events.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [event['kind'] for event in events] == ['operation.started', 'operation.completed']
    payload = json.loads(capsys.readouterr().out)
    assert payload['verdict'] == 'failed'
    assert payload['evidence_persisted'] is False
    assert payload['blocker'] == {'reason_code': 'not_set_up', 'owner': 'setup', 'action': 'daecore setup'}


def test_status_reports_a_variable_that_contradicts_the_recorded_location(tmp_path, monkeypatch, capsys) -> None:
    from argparse import Namespace

    from daecore import home_pointer
    from daecore.cli.commands.status.command import cmd_status

    home = tmp_path / "home"
    home.mkdir()
    (home / "daecore.toml").write_bytes(b"schema_version = 2\n")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    _bound_owners(monkeypatch)
    assert "home_location_override_disagrees" not in build_status_snapshot(requested_root=tmp_path).degradation

    home_pointer.record_home(tmp_path / "recorded")

    assert "home_location_override_disagrees" in build_status_snapshot(requested_root=tmp_path).degradation
    assert cmd_status(Namespace(json=False)) == 0
    assert 'DAECORE_HOME names a different folder than the recorded location' in capsys.readouterr().out


IRIS, DRIVER = 'Intel(R) Iris(R) Xe Graphics', '32.0.101.7095'


@pytest.mark.parametrize('seen, expected_due', [
    # A stopped service cannot say which driver or pace serves now: unknown, not changed.
    (None, None),
    ({'driver': DRIVER, 'pace': 1.2}, None),
    ({'driver': '33.0.101.1000', 'pace': 1.2}, "the GPU, its driver or Daecore's GPU runtime changed since the last timing"),
    ({'driver': DRIVER, 'pace': 2.5}, None),
])
def test_status_shows_why_auto_kept_the_cpu_and_when_to_time_again(tmp_path, monkeypatch, capsys, seen, expected_due):
    from daecore.cli.commands.status.screen import render_status
    from daecore.inference import profile
    from tests._helpers.gpu_timing import gpu_timing

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    _bound_owners(monkeypatch)
    profile.invalidate_cache()
    profile.write_activation(requested_mode='auto', requested_source='auto', profile=profile.get_profile('cpu.r4'),
                             runtime_target=None, onnx_runtime_version='1.24.4', selection_reason='test',
                             verification_detail='test')
    reason = f'the GPU ({IRIS}) was not clearly faster than the CPU (500 ms against 300 ms per passage)'
    profile.write_speed_check(gpu_timing(adapter=IRIS, driver=DRIVER, reason=reason, reranker={
        'gpu_ms': 500.0, 'cpu_ms': 300.0, 'gpu_pace': 1.4, 'cpu_pace': 1.1}))
    if seen is not None:
        monkeypatch.setattr('daecore.daemon.status.build_snapshot', lambda: {
            'alive': True, 'maintenance': {'active': False, 'integrity': 'ok', 'operation': None, 'phase': 'open',
                                           'recovery_required': False, 'action': None},
            'accelerator': {'providers': [], 'label': 'CPU', 'device': IRIS, 'driver': seen['driver']},
            'models': {'reranker': {'state': 'ready', 'pace': seen['pace']}}})

    snapshot = build_status_snapshot(requested_root=tmp_path)

    slowdown = 'Live CPU reranking takes 2.3 times as long as the last check measured' if seen and seen['pace'] == 2.5 else None
    assert snapshot.acceleration_check == {
        'pace_note': slowdown,
        'outcome': 'cpu', 'kept': 'cpu', 'reason': reason, 'measured_at': '2026-12-10T09:00:00+00:00',
        'recheck_due': expected_due, 'fix': 'daecore setup --accelerator auto' if expected_due else None}
    render_status(snapshot)
    shown = capsys.readouterr().out
    assert f'CPU kept: {reason}' in shown
    assert ('fix: daecore setup --accelerator auto' in shown) is bool(expected_due)
    if slowdown:
        assert slowdown in shown and 'GPU timing out of date' not in shown
    if expected_due:
        assert f'GPU timing out of date: {expected_due}' in shown


@pytest.mark.parametrize('saved, running, shown', [
    # A stopped service applies the saved setting only once it starts; a running one within a tick.
    (True, False, 'automatic sync on · starts with Daecore'),
    (True, True, 'automatic sync on '),
    (False, False, 'automatic sync off '),
])
def test_status_shows_the_saved_sync_setting_and_whether_it_is_in_effect(
        tmp_path, monkeypatch, capsys, saved, running, shown) -> None:
    from daecore.cli.commands.status.screen import render_status
    from daecore.daemon.sync_policy import replace_sync_policy

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('COLUMNS', '200')
    _bound_owners(monkeypatch)
    (tmp_path / 'home').mkdir(exist_ok=True)
    replace_sync_policy(automatic=saved)
    if running:
        monkeypatch.setattr('daecore.daemon.status.build_snapshot', lambda: {
            'alive': True, 'maintenance': {'active': False, 'integrity': 'ok', 'operation': None, 'phase': 'open',
                                           'recovery_required': False, 'action': None},
            'live_updates': {'corpus': {'state': 'active'}}})

    render_status(build_status_snapshot(requested_root=tmp_path))

    out = ' '.join(capsys.readouterr().out.split()) + ' '
    assert shown in out
    assert ('starts with Daecore' in out) is (saved and not running)


@pytest.mark.parametrize('repeating', [False, True])
def test_status_never_calls_recall_ready_while_searches_keep_running_out_of_time(
        tmp_path, monkeypatch, capsys, repeating) -> None:
    from dataclasses import replace

    from daecore.cli.commands.status.screen import render_status

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('COLUMNS', '200')
    _bound_owners(monkeypatch)
    (tmp_path / 'home').mkdir(exist_ok=True)
    timeouts = {'count': 2 if repeating else 1, 'repeating': repeating, 'last_at': 1.0, 'stage': 'reranking'}
    monkeypatch.setattr('daecore.daemon.status.build_snapshot', lambda: {
        'alive': True, 'readiness': {'phase': 'ready'}, 'search_timeouts': timeouts,
        'maintenance': {'active': False, 'integrity': 'ok', 'operation': None, 'phase': 'open',
                        'recovery_required': False, 'action': None}})

    snapshot = build_status_snapshot(requested_root=tmp_path)
    assert snapshot.daemon.search_timeouts == timeouts
    render_status(replace(snapshot, runtime=replace(snapshot.runtime, state='up')))

    out = ' '.join(capsys.readouterr().out.split()) + ' '
    assert ('recall timing out' in out) is repeating
    assert ('recall ready' in out) is not repeating
    assert ('2 searches in a row ran out of time in the last 30 minutes, the last spending most of its time '
            'reranking fix: daecore doctor' in out) is repeating


def test_status_says_nothing_of_gpu_timing_for_a_route_the_user_chose(tmp_path, monkeypatch) -> None:
    from daecore.inference import profile
    from tests._helpers.gpu_timing import gpu_timing

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    _bound_owners(monkeypatch)
    profile.invalidate_cache()
    profile.write_activation(requested_mode='cpu', requested_source='explicit', profile=profile.get_profile('cpu.r4'),
                             runtime_target=None, onnx_runtime_version='1.24.4', selection_reason='test',
                             verification_detail='test')
    profile.write_speed_check(gpu_timing('refused', adapter=IRIS, driver=DRIVER, runtime=('onnxruntime==1.0',)))

    assert build_status_snapshot(requested_root=tmp_path).acceleration_check is None
