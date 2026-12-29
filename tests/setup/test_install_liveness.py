"""Daemon recovery and finalization remain part of the public install flow."""

from __future__ import annotations

import io
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest


def staged_uninstall():
    from daecore.daemon.uninstall_transaction import begin_uninstall_transaction
    from daecore.paths import home
    from daecore.setup.uninstall_intent import build_uninstall_intent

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


def finished_uninstall() -> str:
    """The id of a keep-memory uninstall that finished: Daecore may start again only from full setup."""
    from daecore.daemon.uninstall_transaction import (
        commit_uninstall_transaction,
        complete_uninstall_transaction,
    )

    record = staged_uninstall()
    commit_uninstall_transaction(record)
    complete_uninstall_transaction(record.transaction_id, disposition="uninstalled")
    return record.transaction_id


STILL_BLOCKED = "The earlier uninstall keeps Daecore from starting again until setup finishes."


def setup_ending(plan, result) -> str:
    """What setup shows from its verdict on, as one line."""
    from daecore.setup.bootstrap.receipt import completion_verdict, render_completion

    screen = io.StringIO()
    render_completion(plan, result, stream=screen, home="home")
    shown = " ".join(screen.getvalue().split())
    return shown[shown.index(completion_verdict(result)[1]):]


def stopped_service(monkeypatch):
    """A service that does not run, and that setup can start."""
    monkeypatch.setattr("daecore.daemon.trust.daemon_trusted", lambda *_a, **_kw: False)
    monkeypatch.setattr("daecore.relay_support.identity.tcp_alive", lambda *_a: False)
    monkeypatch.setattr("daecore.daemon.spawning.spawn_and_wait", lambda *_a, **_kw: True)


def gpu_change_that_fails(monkeypatch, problem, *, saves=None):
    """A planned change to the GPU that fails with ``problem``, after it saved the record that ``saves`` returns."""
    from daecore.inference import profile

    def change(*_args, **_kwargs):
        if saves is not None:
            profile.restore_record(saves())
        raise RuntimeError(problem)

    monkeypatch.setattr("daecore.inference.profile.resolve_requested",
                        lambda *_a, **_kw: profile.Resolution(profile.get_profile("vulkan.r1"), "release rule matched"))
    monkeypatch.setattr("daecore.inference.accelerator.verify_runtime_provider",
                        lambda *_a, **_kw: (False, "missing provider"))
    monkeypatch.setattr("daecore.daemon.profile_setup.change_device", change)


def device_record(profile_id="vulkan.r1", *, checked_at=None, unfinished=None):
    """A profile record as a device change makes it, now or at ``checked_at``."""
    from daecore.inference import profile

    record = profile.build_activation_record(
        requested_mode="auto", requested_source="auto", profile=profile.get_profile(profile_id), runtime_target=None,
        onnx_runtime_version="test-runtime", selection_reason="test", verification_detail="test",
        acceleration_unfinished=unfinished)
    if checked_at is None:
        return record
    return replace(record, verification={**record.verification, "verified_at": checked_at})


def unwritable_record(monkeypatch):
    def unwritable(**_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("daecore.inference.profile.write_activation", unwritable)


def test_setup_refuses_a_linked_retained_memory_marker(apply_install_plan, tmp_path):
    from daecore.paths import home
    from daecore.setup.bootstrap.types import InstallPreparationError

    finished_uninstall()
    marker = home() / 'orphaned.json'
    marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        marker.symlink_to(tmp_path / 'missing')
    except OSError as exc:
        pytest.skip(f'creating test links requires permission: {exc}')
    with pytest.raises(InstallPreparationError):
        apply_install_plan()
    assert marker.is_symlink()


def test_reinstall_refuses_another_home_before_setup_writes(apply_install_plan, tmp_path, monkeypatch, capsys):
    from daecore.setup.bootstrap.types import InstallPreparationError

    finished_uninstall()
    other = tmp_path / 'unrelated'
    monkeypatch.setenv('DAECORE_HOME', str(other))
    with pytest.raises(InstallPreparationError):
        apply_install_plan()
    assert 'another' in capsys.readouterr().err
    assert not (other / 'daecore.toml').exists()


@pytest.mark.parametrize("damaged", [b'{', b'{}', b'{"schema": 1}', b'\xff', None])
def test_reinstall_cannot_skip_verifying_retained_memory(apply_install_plan, damaged, capsys):
    from daecore.daemon.uninstall_transaction import read_uninstall_transaction
    from daecore.paths import home
    from daecore.setup.bootstrap.types import InstallPreparationError

    finished_uninstall()
    marker = home() / "orphaned.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    if damaged is None:
        marker.mkdir()
    else:
        marker.write_bytes(damaged)
    with pytest.raises(InstallPreparationError):
        apply_install_plan()
    assert "orphaned.json" in capsys.readouterr().err
    assert read_uninstall_transaction().disposition == "uninstalled"
    assert marker.is_dir() if damaged is None else marker.read_bytes() == damaged


@pytest.mark.parametrize("recover,spawn", [(True, True), (False, False), (True, False)])
def test_stale_listener_is_replaced_before_spawn_and_failure_blocks_doctor(
    apply_install_plan,
    install_commands,
    monkeypatch,
    recover,
    spawn,
):
    from daecore.daemon import spawning

    calls = []
    monkeypatch.setattr("daecore.daemon.trust.daemon_trusted", lambda *_a, **_kw: False)
    listening = [True]
    monkeypatch.setattr("daecore.relay_support.identity.tcp_alive", lambda *_a, **_kw: listening[0])
    monkeypatch.setattr(
        "daecore.daemon.trust.resolve_endpoint",
        lambda: ("https://127.0.0.1:7424/mcp", "127.0.0.1", 7424, False),
    )

    def replace_listener(host, port):
        calls.append(("replace", host, port))
        listening[0] = False
        return recover

    def start(host, port):
        calls.append(("spawn", host, port, False))
        return None

    monkeypatch.setattr("daecore.daemon.replacement.recover_untrusted_daemon", replace_listener)
    monkeypatch.setattr(spawning, "spawn_detached", start)
    monkeypatch.setattr(spawning, "wait_for_daemon", lambda *_a, **_kw: spawn)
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
    monkeypatch.setattr("daecore.daemon.trust.daemon_trusted", lambda *_a, **_kw: False)
    monkeypatch.setattr("daecore.relay_support.identity.tcp_alive", lambda *_a: False)

    def spawn(*_args, install_transaction_id, recover_untrusted):
        assert recover_untrusted is True
        calls.append(install_transaction_id)
        assert read_uninstall_transaction().transaction_id == record.transaction_id
        return True

    monkeypatch.setattr("daecore.daemon.spawning.spawn_and_wait", spawn)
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


EARLIER = "2026-01-01T00:00:00+00:00"


@pytest.mark.parametrize("fault, lifted", [
    ("none", True), ("late", True), ("health", False), ("doctor", False), ("undone", False),
    ("record", False), ("earlier-record", False), ("restored-record", False),
])
def test_reinstall_with_unfinished_acceleration_lifts_the_block_only_after_the_core_is_proven(
    apply_install_plan, install_commands, monkeypatch, fault, lifted,
):
    """An unfinished GPU step leaves a verified installation, which must be able to start again, also when the step
    failed late, after the device changed.

    A failed service or Doctor check keeps the block, and so does a profile record that this setup did not make."""
    from daecore.daemon.uninstall_transaction import read_uninstall_transaction
    from daecore.inference import profile

    uninstall = finished_uninstall()
    stopped_service(monkeypatch)
    problem, saves = "the driver is too old", None
    if fault == "late":
        problem, saves = "the health registration failed", device_record
    elif fault == "health":
        install_commands["health"] = OSError("health did not finish")
    elif fault == "doctor":
        install_commands["doctor"] = 1
    elif fault == "undone":
        # A change that stopped part-way has saved its record too. The service undoes it before it serves.
        def start(*_args, **_kwargs):
            profile.remove_state()
            return True

        saves = device_record
        monkeypatch.setattr("daecore.daemon.spawning.spawn_and_wait", start)
    elif fault == "earlier-record":
        profile.restore_record(device_record(profile.FLOOR_PROFILE.profile_id, checked_at=EARLIER, unfinished={
            "profile": "vulkan.r1", "reason": "an earlier setup", "repair": "daecore setup --accelerator vulkan",
            "recorded_at": EARLIER}))
    elif fault == "restored-record":
        saves = partial(device_record, checked_at=EARLIER)
        profile.restore_record(saves())
    if fault in {"record", "earlier-record"}:
        unwritable_record(monkeypatch)
    gpu_change_that_fails(monkeypatch, problem, saves=saves)

    plan, result = apply_install_plan()
    assert result.exit_code == (1 if fault in {"health", "doctor"} else 4), result.readiness
    remaining = read_uninstall_transaction()
    assert (remaining and remaining.transaction_id) == (None if lifted else uninstall)
    # Where a record exists, it reads back, so only its age or a failed check can keep the block.
    assert (profile.active_profile().provenance == "record") is (fault not in {"record", "undone"})
    ending = setup_ending(plan, result)
    assert (STILL_BLOCKED in ending) is not lifted
    if lifted:
        assert result.readiness.status == "partial"
        assert ending.endswith("fix: daecore setup --accelerator auto")


@pytest.mark.parametrize("before, ending", [
    ("cpu.r4", "the device changed, but its setup did not finish"),
    ("vulkan.r1", "searches use the test GPU"),
])
def test_a_failed_gpu_change_says_the_device_changed_only_when_it_did(
    apply_install_plan, install_commands, monkeypatch, before, ending,
):
    """A change that fails can put back an earlier setup's record of the same device."""
    from daecore.inference import profile

    profile.restore_record(device_record(before, checked_at=EARLIER))
    monkeypatch.setattr("daecore.setup.bootstrap.words.serving_device", lambda: "test GPU")
    gpu_change_that_fails(monkeypatch, "the health registration failed", saves=device_record)

    _plan, result = apply_install_plan()
    assert [step.note for step in result.steps if step.status == "unfinished"] == [
        f"the health registration failed; {ending}"]


@pytest.mark.parametrize("uninstalled", [False, True])
@pytest.mark.parametrize("fault, alone, behind_the_block", [
    ("doctor", "daecore doctor", "clear the problems above, then run daecore setup --host codex --yes"),
    ("record", "daecore setup --accelerator <auto|cpu|cuda|vulkan|metal>", "daecore setup --host codex --yes"),
])
def test_behind_an_uninstalls_block_setup_ends_with_the_one_command_that_lifts_it(
    apply_install_plan, install_commands, monkeypatch, fault, alone, behind_the_block, uninstalled,
):
    """Doctor can pass once the problem is gone and still leave Daecore unable to start, and a device change is refused."""
    if uninstalled:
        finished_uninstall()
        stopped_service(monkeypatch)
    if fault == "doctor":
        install_commands["doctor"] = 1
    else:
        gpu_change_that_fails(monkeypatch, "the driver is too old")
        unwritable_record(monkeypatch)

    ending = setup_ending(*apply_install_plan())
    assert ending.endswith(f"fix: {behind_the_block if uninstalled else alone}")
    assert (STILL_BLOCKED in ending) is uninstalled


def test_cli_reports_recovery_of_an_earlier_uncommitted_uninstall_before_new_install(
    install_project,
    install_commands,
    capsys,
):
    from daecore.setup import bootstrap as install
    from daecore.setup.bootstrap.types import InstallOptions

    staged_uninstall()
    rc = install.run_install(
        InstallOptions(
            skip=frozenset(),
            yes=True,
            refresh_templates=False,
            host=("codex",),
            commands=install_commands["commands"],
        )
    )
    assert rc == 0
    assert "Undid an earlier uninstall that did not finish" in capsys.readouterr().out


@pytest.mark.parametrize("fault", ["none", "skip", "sharing", "changed"])
def test_orphan_marker_is_released_only_after_verified_readiness_and_successful_removal(
    apply_install_plan,
    install_project,
    install_commands,
    monkeypatch,
    fault,
):
    from daecore.paths import home
    from daecore.setup.uninstall_manifest import write_orphaned_manifest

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
