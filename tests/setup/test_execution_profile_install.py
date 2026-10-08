"""Execution-profile choices and update outcomes through the installer."""

from __future__ import annotations

import io
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace

import pytest

from daecore import term
from daecore.inference import profile
from daecore.paths import home
from daecore.setup import install
from daecore.setup.install.types import InstallOptions, InstallPreparationError
from tests._helpers.install_commands import unreachable_install_commands


def select(monkeypatch, profile_id):
    selected = profile.get_profile(profile_id)
    assert selected is not None
    monkeypatch.setattr(
        "daecore.inference.profile.resolve_requested",
        lambda *_a, **_kw: profile.Resolution(selected, "release rule matched"),
    )
    return selected


@contextmanager
def prepared(project, **changes):
    options = replace(
        InstallOptions(
            skip=frozenset(),
            yes=True,
            refresh_templates=False,
            project_root=project,
            host=("codex",),
            commands=unreachable_install_commands(),
            allow_editable_runtime=True,
            accelerator="auto",
        ),
        **changes,
    )
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(options, flow=flow)
        try:
            yield plan, flow
        finally:
            plan.close()


def record(selected):
    profile.write_activation(
        requested_mode=selected.mode,
        requested_source="explicit",
        profile=selected,
        runtime_target=None,
        onnx_runtime_version="test-runtime",
        selection_reason="controlled update owner",
        verification_detail="controlled provider proof",
    )


@pytest.mark.parametrize(
    "profile_id,available", [("vulkan.r1", False), ("vulkan.r1", True), ("cpu.r3", False)]
)
def test_preparation_resolves_one_profile_without_applying_it(
    install_project, install_commands, monkeypatch, profile_id, available
):
    selected = select(monkeypatch, profile_id)
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider",
        lambda *_a: (available, "observed provider"),
    )
    with prepared(install_project) as (plan, _flow):
        assert plan.accelerator.action == ("record" if available else "activate")
        assert plan.accelerator.profile_id == profile_id
        assert plan.accelerator.mode == selected.mode
        assert plan.accelerator.requested_source == "auto"
    assert profile.active_profile().provenance == "unconfigured"
    assert not (home() / "daecore.toml").exists()
    assert install_commands["calls"] == []


def test_available_cpu_profile_is_recorded_when_the_approved_plan_is_applied(
    apply_install_plan, install_commands
):
    _, result = apply_install_plan()
    assert result.exit_code == 0
    active = profile.active_profile()
    assert active.provenance == "record"
    assert active.profile.profile_id == "cpu.r3"
    assert active.record.acceleration_unfinished is None


@pytest.mark.parametrize("profile_id", ["vulkan.r1", "cpu.r3"])
def test_activation_uses_update_after_base_work_and_verifies_its_persisted_result(
    apply_install_plan,
    install_project,
    install_commands,
    monkeypatch,
    profile_id,
):
    from daecore.workspace.registry import load_registry

    selected = select(monkeypatch, profile_id)
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider",
        lambda *_a: (False, "replacement required"),
    )
    monkeypatch.setattr("daecore.daemon.update.direct_artifact_origin", lambda: None)
    commands = []
    real_run = subprocess.run

    def update(command, **kwargs):
        if command[:4] != [sys.executable, "-m", "daecore.cli", "update"]:
            return real_run(command, **kwargs)
        commands.append(command)
        assert [call[0] for call in install_commands["calls"]] == ["models"]
        assert len(load_registry().workspaces) == 1
        assert (install_project.parent / "user" / ".codex" / "AGENTS.md").exists()
        child = real_run(
            [
                sys.executable,
                "-c",
                (
                    "from daecore.operations.lease import acquire_operation_admission_lease; "
                    "lease = acquire_operation_admission_lease(exclusive=True, timeout_sec=0.2); "
                    'assert lease is not None, "installer still holds admission"; lease.release()'
                ),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert child.returncode == 0, child.stderr
        record(selected)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", update)
    _, result = apply_install_plan(accelerator=selected.mode)
    assert result.exit_code == 0, result.readiness
    assert commands == [
        [sys.executable, "-m", "daecore.cli", "update", "--accelerator", selected.mode]
    ]
    assert profile.active_profile().profile == selected
    assert install_commands["calls"][-1][0] == "doctor"


@pytest.mark.parametrize("mode", ["failed-update", "unrecorded-success", "dead-daemon"])
def test_unfinished_acceleration_keeps_cpu_and_requires_real_readiness(
    apply_install_plan,
    install_commands,
    monkeypatch,
    mode,
):
    select(monkeypatch, "vulkan.r1")
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider",
        lambda *_a: (False, "missing provider"),
    )
    monkeypatch.setattr("daecore.daemon.update.direct_artifact_origin", lambda: None)
    real_run = subprocess.run

    def update(command, **kwargs):
        if command[:4] == [sys.executable, "-m", "daecore.cli", "update"]:
            return subprocess.CompletedProcess(command, 0 if mode == "unrecorded-success" else 3)
        return real_run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", update)
    if mode == "dead-daemon":
        monkeypatch.setattr(
            "daecore.daemon.process_control.daemon_trusted", lambda *_a, **_kw: False
        )
        monkeypatch.setattr("daecore.relay_support.identity.tcp_alive", lambda *_a: False)
        monkeypatch.setattr(
            "daecore.daemon.process_control.spawn_and_wait", lambda *_a, **_kw: False
        )
    _, result = apply_install_plan(accelerator="auto")
    active = profile.active_profile()
    assert active.profile.profile_id == "cpu.r3"
    assert active.record.acceleration_unfinished["profile"] == "vulkan.r1"
    assert result.exit_code == (1 if mode == "dead-daemon" else 4)
    assert result.readiness.verified is (mode != "dead-daemon")
    if mode != "dead-daemon":
        assert result.readiness.retry_command == "daecore update --accelerator auto"
    assert "doctor" not in [call[0] for call in install_commands["calls"]]


def test_resolution_fault_reports_unfinished_cpu_instead_of_hiding_it(
    apply_install_plan, install_commands, monkeypatch
):
    def failure(*_a, **_kw):
        raise RuntimeError("runtime unavailable")

    monkeypatch.setattr("daecore.inference.profile.resolve_requested", failure)
    plan, result = apply_install_plan(accelerator="auto")
    assert plan.accelerator.action == "unfinished"
    assert result.exit_code == 4
    assert result.readiness.verified
    assert "runtime unavailable" in result.readiness.detail
    assert profile.active_profile().profile.profile_id == "cpu.r3"


def test_unsupported_explicit_profile_refuses_before_any_plan_application(
    install_project, install_commands, monkeypatch, capsys
):
    def refuse(*_a, **_kw):
        raise profile.ProfileNotSupported("cuda", "no NVIDIA GPU detected", ("cpu", "vulkan"))

    monkeypatch.setattr("daecore.inference.profile.resolve_requested", refuse)
    with pytest.raises(InstallPreparationError) as failure:
        with prepared(install_project, accelerator="cuda"):
            pytest.fail("unsupported profile was prepared")
    assert failure.value.exit_code == 2
    assert "supported modes here: cpu, vulkan" in capsys.readouterr().err
    assert profile.active_profile().provenance == "unconfigured"
    assert install_commands["calls"] == []


@pytest.mark.parametrize("origin", ["wheel", "source"])
def test_update_origin_is_carried_or_reported_as_unfinished(
    apply_install_plan,
    install_project,
    install_commands,
    monkeypatch,
    origin,
):
    selected = select(monkeypatch, "vulkan.r1")
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider",
        lambda *_a: (False, "missing provider"),
    )
    source = install_project.parent / "checkout"
    source.mkdir()
    monkeypatch.setattr(
        "daecore.daemon.update.direct_artifact_origin",
        lambda: str(source) if origin == "source" else "file:///C:/dist/daecore.whl",
    )
    real_run = subprocess.run
    commands = []

    def update(command, **kwargs):
        if command[:4] != [sys.executable, "-m", "daecore.cli", "update"]:
            return real_run(command, **kwargs)
        commands.append(command)
        record(selected)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", update)
    _, result = apply_install_plan(accelerator="auto")
    if origin == "source":
        assert result.exit_code == 0, result.readiness
        assert commands[0][-2:] == ["--source", str(source)]
    else:
        assert commands == []
        assert result.exit_code == 4
        assert "daecore update --source <local-tree> --accelerator vulkan" in result.readiness.detail


def test_a_transition_left_pending_after_update_is_reported_unfinished(
    apply_install_plan, install_project, install_commands, monkeypatch
):
    """Install never runs a refresh to finish an update; a pending transition is the update's to converge."""
    selected = select(monkeypatch, "vulkan.r1")
    candidate = install_project.parent / "candidate"
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider",
        lambda *_a: (False, "missing provider"),
    )
    monkeypatch.setattr("daecore.daemon.update.direct_artifact_origin", lambda: None)
    real_run = subprocess.run
    commands = []

    def update(command, **kwargs):
        if command[:3] != [sys.executable, "-m", "daecore.cli"]:
            return real_run(command, **kwargs)
        commands.append(command[3])
        record(profile.FLOOR_PROFILE)
        profile.record_pending(
            profile=selected,
            runtime_target=str(candidate),
            reason="runtime-transition",
            served_generation=1,
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", update)
    _, result = apply_install_plan(accelerator="auto")
    assert commands == ["update"]
    assert result.exit_code == 4, result.readiness
    assert result.readiness.retry_command == "daecore update --accelerator auto"


def test_skipped_models_do_not_resolve_or_record_a_profile(
    apply_install_plan, install_commands, monkeypatch
):
    monkeypatch.setattr(
        "daecore.inference.profile.resolve_requested",
        lambda *_a, **_kw: pytest.fail("skipped model work was resolved"),
    )
    _, result = apply_install_plan(skip=frozenset({"models"}))
    assert result.exit_code == 4
    assert profile.active_profile().provenance == "unconfigured"
    assert "models" not in [call[0] for call in install_commands["calls"]]
