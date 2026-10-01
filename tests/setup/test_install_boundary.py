"""The same prepared intent reaches application without private step routing."""

from __future__ import annotations

import ast
import io
from dataclasses import replace
from pathlib import Path

import pytest

from daecore import term
from daecore.paths import home
from daecore.setup import install
from daecore.setup.install.types import InstallOptions


def options(project: Path) -> InstallOptions:
    return InstallOptions(
        skip=frozenset({"models", "refresh", "doctor"}),
        yes=True,
        refresh_templates=False,
        project_root=project,
        host=("codex",),
        allow_editable_runtime=True,
    )


@pytest.fixture
def project(tmp_path, monkeypatch):
    user = tmp_path / "user"
    codex = user / ".codex"
    codex.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setenv("USERPROFILE", str(user))
    monkeypatch.setenv("CODEX_HOME", str(codex))
    monkeypatch.setenv("COPILOT_HOME", str(user / ".copilot"))
    monkeypatch.setenv("DAECORE_HOME", str(user / ".daecore"))
    monkeypatch.setenv("DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME", "1")
    root = tmp_path / "workspace"
    root.mkdir()
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope("daecore.cli.install", initiator=Initiator.CLI):
        yield root


def test_prepare_is_read_only_and_apply_keeps_the_approved_host_and_workspace(project):
    from daecore.workspace.registry import load_registry, registry_path

    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(options(project), flow=flow)
        try:
            assert not (home() / "daecore.toml").exists()
            assert not registry_path().exists()
            assert plan.setup_hosts == ("codex",)
            entry = plan.workspace_intake.entry
            assert entry is not None
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 4  # Explicitly skipped verification cannot be ready.
    assert result.readiness.status == "partial"
    assert load_registry().get(entry.workspace_id) == entry
    assert any(
        receipt.host == "codex" and receipt.activation == "restart_required"
        for receipt in result.host_activations
    )
    assert (Path.home() / ".codex" / "AGENTS.md").is_file()


def test_application_passes_the_exact_approved_host_subplan_to_its_owner(project, monkeypatch):
    from daecore.setup.cli import apply_setup_plan

    calls = []

    def apply_setup(plan, **kwargs):
        calls.append(plan)
        return apply_setup_plan(plan, **kwargs)

    monkeypatch.setattr("daecore.setup.cli.apply_setup_plan", apply_setup)
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(options(project), flow=flow)
        try:
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 4
    assert calls == [plan.setup]
    assert calls[0] is plan.setup


@pytest.mark.parametrize(
    "changed,existing_host", [("authority", False), ("host", False), ("host", True)]
)
def test_changed_approval_preimage_refuses_before_any_application(project, changed, existing_host):
    if existing_host:
        (Path.home() / ".codex" / "AGENTS.md").write_text("# Existing operator notes\n")
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(options(project), flow=flow)
        try:
            target = (
                home() / "daecore.toml"
                if changed == "authority"
                else Path.home() / ".codex" / "AGENTS.md"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"operator edit after preparation\n")
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 1
    assert result.steps == ()
    assert target.read_bytes() == b"operator edit after preparation\n"
    other = (
        Path.home() / ".codex" / "AGENTS.md" if changed == "authority" else home() / "daecore.toml"
    )
    assert not other.exists()


def test_prepare_does_not_apply_recovery_for_an_earlier_operation(project, monkeypatch):
    monkeypatch.setattr(
        "daecore.daemon.uninstall_transaction.recover_uninstall_transaction",
        lambda: pytest.fail("new-plan preparation must not execute prior recovery"),
    )
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(options(project), flow=flow)
        plan.close()
    assert not (home() / "daecore.toml").exists()


def test_apply_refuses_a_different_home_even_without_host_or_workspace_steps(project, monkeypatch):
    approved_home = home()
    other_home = approved_home.with_name("other-home")
    intent = replace(options(project), skip=frozenset({"models", "setup", "absorb", "refresh", "doctor"}))
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(intent, flow=flow)
        try:
            monkeypatch.setenv("DAECORE_HOME", str(other_home))
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 1
    assert result.steps == ()
    assert not (approved_home / "daecore.toml").exists()
    assert not (other_home / "daecore.toml").exists()


def test_apply_rechecks_filesystem_properties_before_provisioning(project, monkeypatch):
    from daecore.storage.database import fs_safety

    fs_safety.invalidate_path(home())
    from types import SimpleNamespace

    drive_type = 3  # Local disk, then a remote volume at the same path.
    monkeypatch.setattr(fs_safety, "_is_windows", lambda: True)
    monkeypatch.setattr(fs_safety, "_drive_type", lambda _root: drive_type)
    monkeypatch.setattr(
        fs_safety, "_stat_no_follow",
        lambda _path: SimpleNamespace(st_file_attributes=0, st_reparse_tag=0),
    )
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(options(project), flow=flow)
        try:
            drive_type = 4
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
            fs_safety.invalidate_path(home())
    assert result.exit_code == 1
    assert result.steps == ()
    assert not (home() / "daecore.toml").exists()
    assert not (Path.home() / ".codex" / "AGENTS.md").exists()


def test_step_modules_do_not_route_private_collaborators_through_the_cli():
    directory = Path(install.__file__).parent
    for path in directory.glob("*.py"):
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "daecore.setup.install" for alias in node.names), path
            if isinstance(node, ast.ImportFrom) and node.module == "daecore.setup.install":
                assert all(not alias.name.startswith("_") for alias in node.names), path
    assert not hasattr(install, "_apply_refresh_install_plan")
    assert not hasattr(install, "_resolve_runtime_config_plan")


def test_host_setup_is_independent_of_project_instructions(project, monkeypatch):
    from daecore.setup import cli as setup_cli

    instruction = project / "AGENTS.md"
    instruction.write_text("# Project instructions\nKeep this file unchanged.\n")
    monkeypatch.chdir(project)
    assert setup_cli.main(["--host", "codex", "--yes", "--allow-editable-runtime"]) == 0
    assert setup_cli.main(["--check", "--allow-editable-runtime"]) == 0
    assert instruction.read_text() == "# Project instructions\nKeep this file unchanged.\n"
    assert (Path.home() / ".codex" / "AGENTS.md").is_file()
    another_project = project.parent / "another-project"
    another_project.mkdir()
    monkeypatch.chdir(another_project)
    assert setup_cli.main(["--check", "--allow-editable-runtime"]) == 0
    assert list(another_project.iterdir()) == []


@pytest.mark.parametrize(
    "command_result,expected_rc",
    [
        (None, 0),
        (0, 0),
        (5, 5),
        (-2, -2),
        ({"ok": True}, 1),
        (["ok"], 1),
        ("ok", 1),
        (True, 1),
        (False, 1),
        (AttributeError("missing command argument"), 1),
    ],
)
def test_model_command_result_is_reported_through_the_applied_plan(
    project,
    monkeypatch,
    capsys,
    command_result,
    expected_rc,
):
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider", lambda *_a: (True, "CPU")
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.inspect_runtime_identity",
        lambda *_a: ("cpu", "test-runtime"),
    )
    calls = []

    def prepare_models(args, *, config_override, connected):
        calls.append(config_override)
        assert args.config is None
        assert connected is True
        if isinstance(command_result, Exception):
            raise command_result
        return command_result

    monkeypatch.setattr("daecore.cli.models_commands.cmd_models_prepare", prepare_models)
    intent = replace(
        options(project),
        accelerator="cpu",
        skip=frozenset({"setup", "absorb", "refresh", "doctor"}),
    )
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(intent, flow=flow)
        try:
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert calls == [plan.runtime_config.config]
    step = next(step for step in result.steps if step.name == "models")
    assert step.rc == expected_rc
    assert step.status == ("ok" if expected_rc == 0 else "failed")
    assert result.exit_code == (4 if expected_rc == 0 else 1)
    if isinstance(command_result, AttributeError):
        assert "missing command argument" in capsys.readouterr().err
    elif command_result is not None and type(command_result) is not int:
        assert "returned unexpected type" in capsys.readouterr().err
