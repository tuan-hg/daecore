"""Daemon recovery and finalization remain part of the public install flow."""

from __future__ import annotations

from pathlib import Path

import pytest


def staged_uninstall():
    from daecore.daemon.uninstall_transaction import (
        begin_uninstall_transaction,
        build_uninstall_intent,
    )
    from daecore.paths import home

    root = home().resolve()
    return begin_uninstall_transaction(
        build_uninstall_intent(
            items=[],
            purge=False,
            system_home=root,
            home_id=None,
            manifest_version="test",
            manifest_created_at="2026-09-13T00:00:00+00:00",
            record_count=0,
            bundle_proof={
                "home": str(root),
                "home_id": None,
                "provider": None,
                "stores": [],
                "erasure_present": False,
                "erasure_marker_count": 0,
                "record_count": 0,
            },
        )
    )


@pytest.mark.parametrize("recover,spawn", [(True, True), (False, False), (True, False)])
def test_stale_listener_is_replaced_before_spawn_and_failure_blocks_doctor(
    apply_install_plan,
    install_commands,
    monkeypatch,
    recover,
    spawn,
):
    from daecore.daemon import process_control as control

    calls = []
    monkeypatch.setattr("daecore.daemon.process_control.daemon_trusted", lambda *_a, **_kw: False)
    listening = [True]
    monkeypatch.setattr("daecore.relay_support.identity.tcp_alive", lambda *_a, **_kw: listening[0])
    monkeypatch.setattr(
        "daecore.daemon.process_control.resolve_endpoint",
        lambda: ("http://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )

    def replace_listener(host, port):
        calls.append(("replace", host, port))
        listening[0] = False
        return recover

    def start(host, port):
        calls.append(("spawn", host, port, False))
        return None

    monkeypatch.setattr("daecore.daemon.process_control.recover_untrusted_daemon", replace_listener)
    monkeypatch.setattr(control, "spawn_detached", start)
    monkeypatch.setattr(control, "wait_for_daemon", lambda *_a, **_kw: spawn)
    _, result = apply_install_plan()
    assert calls == [("replace", "127.0.0.1", 7424)] + (
        [("spawn", "127.0.0.1", 7424, False)] if recover else []
    )
    assert result.exit_code == (0 if recover and spawn else 1)
    assert ("doctor" in [call[0] for call in install_commands["calls"]]) == (recover and spawn)


def test_explicit_daemon_off_withholds_readiness_without_overriding_it(
    apply_install_plan, install_commands, monkeypatch
):
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "off")
    _, result = apply_install_plan()
    assert result.exit_code == 1
    assert "DAECORE_DAEMON_MODE=off" in result.readiness.detail
    assert "connect" not in [call[0] for call in install_commands["calls"]]


@pytest.mark.parametrize("verified", [False, True])
def test_reinstall_passes_only_the_completed_transaction_to_spawn_and_clears_it_after_proof(
    apply_install_plan,
    install_commands,
    monkeypatch,
    verified,
):
    from daecore.daemon.uninstall_transaction import (
        commit_uninstall_transaction,
        complete_uninstall_transaction,
        read_uninstall_transaction,
    )

    record = staged_uninstall()
    commit_uninstall_transaction(record)
    complete_uninstall_transaction(record.transaction_id, disposition="uninstalled")
    calls = []
    monkeypatch.setattr("daecore.daemon.process_control.daemon_trusted", lambda *_a, **_kw: False)
    monkeypatch.setattr("daecore.relay_support.identity.tcp_alive", lambda *_a: False)

    def spawn(*_args, install_transaction_id, recover_untrusted):
        assert recover_untrusted is True
        calls.append(install_transaction_id)
        assert read_uninstall_transaction().transaction_id == record.transaction_id
        return True

    monkeypatch.setattr("daecore.daemon.process_control.spawn_and_wait", spawn)
    if not verified:
        install_commands["health"] = OSError("health did not finish")
    _, result = apply_install_plan()
    assert calls == [record.transaction_id]
    assert result.exit_code == (0 if verified else 1), result.readiness
    assert next(step for step in result.steps if step.name == "setup").status == "ok"
    remaining = read_uninstall_transaction()
    if verified:
        assert remaining is None
    else:
        assert remaining.transaction_id == record.transaction_id


def test_cli_reports_recovery_of_an_earlier_uncommitted_uninstall_before_new_install(
    install_project,
    install_commands,
    capsys,
):
    from daecore.setup import install
    from daecore.setup.install.types import InstallOptions

    staged_uninstall()
    rc = install.run_install(
        InstallOptions(
            skip=frozenset(),
            yes=True,
            refresh_templates=False,
            project_root=install_project,
            host=("codex",),
            commands=install_commands["commands"],
            allow_editable_runtime=True,
            accelerator="cpu",
        )
    )
    assert rc == 0
    assert "prior uninstall recovery applied" in capsys.readouterr().out


@pytest.mark.parametrize("fault", ["none", "skip", "sharing", "changed"])
def test_orphan_marker_is_released_only_after_verified_readiness_and_successful_removal(
    apply_install_plan,
    install_project,
    install_commands,
    monkeypatch,
    fault,
):
    from daecore.paths import home
    from daecore.setup.uninstall import write_orphaned_manifest

    assert write_orphaned_manifest(version="test", record_count=0)[0]
    marker = home() / "orphaned.json"
    before = marker.read_bytes()
    real_unlink = Path.unlink

    def unlink(path, *args, **kwargs):
        if fault == "sharing" and path == marker:
            raise PermissionError("held by scanner")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    commands = install_commands["commands"]
    if fault == "changed":

        def doctor(*_a, **_kw):
            assert write_orphaned_manifest(version="changed", record_count=2)[0]
            return install_commands['result']

        monkeypatch.setattr('daecore.doctor.session.run_doctor', doctor)
    _, result = apply_install_plan(
        skip=frozenset({"doctor"}) if fault == "skip" else frozenset(), commands=commands,
    )
    assert result.exit_code == {"none": 0, "skip": 4, "sharing": 1, "changed": 1}[fault], (
        result.readiness
    )
    if fault == "none":
        assert not marker.exists()
    elif fault == "changed":
        assert "changed during installation" in result.readiness.detail
        assert marker.read_bytes() != before
    else:
        assert marker.read_bytes() == before
    if fault == "sharing":
        assert "could not be removed" in result.readiness.detail
