"""The same prepared intent reaches application without private step routing."""

from __future__ import annotations

import ast
import io
from dataclasses import replace
from pathlib import Path

import pytest

from daecore import term
from daecore.paths import home
from daecore.setup import bootstrap as install
from daecore.setup.bootstrap.types import InstallOptions
from tests._helpers.install_commands import unreachable_install_commands
from tests._helpers.setup import run_host_setup


def options(project: Path) -> InstallOptions:
    return InstallOptions(
        skip=frozenset({"refresh", "doctor"}),
        yes=True,
        refresh_templates=False,
        host=("codex",),
        commands=unreachable_install_commands(),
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
    root = tmp_path / "workspace"
    root.mkdir()
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope("daecore.cli.install", initiator=Initiator.CLI):
        yield root


def test_prepare_is_read_only_and_apply_keeps_the_approved_host_without_registration(project, install_commands):
    from daecore.workspace.registry import load_registry, registry_path

    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(replace(options(project), commands=install_commands['commands']), flow=flow)
        try:
            assert not (home() / "daecore.toml").exists()
            assert not registry_path().exists()
            assert plan.setup_hosts == ("codex",)
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 4  # Explicitly skipped verification cannot be ready.
    assert result.readiness.status == "partial"
    assert '--skip' not in result.readiness.retry_command
    assert '--yes' not in result.readiness.retry_command
    assert load_registry().workspaces == ()
    assert any(
        receipt.host == "codex" and receipt.activation == "restart_required"
        for receipt in result.host_activations
    )
    assert (Path.home() / ".codex" / "AGENTS.md").is_file()


def test_application_passes_the_exact_approved_host_subplan_to_its_owner(project, monkeypatch, install_commands):
    from daecore.setup.cli import apply_setup_plan

    calls = []

    def apply_setup(plan, **kwargs):
        calls.append(plan)
        return apply_setup_plan(plan, **kwargs)

    monkeypatch.setattr("daecore.setup.cli.apply_setup_plan", apply_setup)
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(replace(options(project), commands=install_commands['commands']), flow=flow)
        try:
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 4
    assert calls == [plan.setup]
    assert calls[0] is plan.setup


@pytest.mark.parametrize("changed", ["authority", "host"])
def test_changed_approval_preimage_refuses_before_any_application(project, changed):
    """Daecore's own settings file, or an agent file that appeared after preparation, refuses the install."""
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


def test_an_edit_beside_daecores_section_after_preparation_is_kept(project, install_commands):
    """Agent apps rewrite their own files while setup runs; preparation approved only Daecore's section."""
    agents = Path.home() / ".codex" / "AGENTS.md"
    agents.write_text("# Existing operator notes\n")
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(replace(options(project), commands=install_commands['commands']), flow=flow)
        try:
            agents.write_text("# Existing operator notes\n\nAdded while setup ran.\n")
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 4  # Explicitly skipped verification cannot be ready.
    text = agents.read_text()
    assert text.startswith("# Existing operator notes\n\nAdded while setup ran.\n")
    assert "daecore-setup:begin section=daecore-continuity" in text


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
    intent = replace(options(project), skip=frozenset({"setup", "refresh", "doctor"}))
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


def test_apply_rechecks_filesystem_properties_before_provisioning(project):
    from daecore.storage.database import invalidate_path

    invalidate_path(home())
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(options(project), flow=flow)
        try:
            # The approved home becomes a retained backup after approval.
            home().mkdir(parents=True, exist_ok=True)
            (home() / "daecore.retired.json").write_text("{}", encoding="utf-8")
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
            invalidate_path(home())
    assert result.exit_code == 1
    assert result.steps == ()
    assert not (home() / "daecore.toml").exists()
    assert not (Path.home() / ".codex" / "AGENTS.md").exists()


def test_step_modules_do_not_route_private_collaborators_through_the_cli():
    directory = Path(install.__file__).parent
    for path in directory.glob("*.py"):
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "daecore.setup.bootstrap" for alias in node.names), path
            if isinstance(node, ast.ImportFrom) and node.module == "daecore.setup.bootstrap":
                assert all(not alias.name.startswith("_") for alias in node.names), path
    assert not hasattr(install, "_apply_refresh_install_plan")
    assert not hasattr(install, "_resolve_runtime_config_plan")


def test_host_setup_is_independent_of_project_instructions(project, monkeypatch):
    instruction = project / "AGENTS.md"
    instruction.write_text("# Project instructions\nKeep this file unchanged.\n")
    monkeypatch.chdir(project)
    assert run_host_setup(["--host", "codex", "--yes"]) == 0
    assert run_host_setup(["--check"]) == 0
    assert instruction.read_text() == "# Project instructions\nKeep this file unchanged.\n"
    assert (Path.home() / ".codex" / "AGENTS.md").is_file()
    another_project = project.parent / "another-project"
    another_project.mkdir()
    monkeypatch.chdir(another_project)
    assert run_host_setup(["--check"]) == 0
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
    import sys
    monkeypatch.setattr('daecore.daemon.runtime.current_target', lambda: Path(sys.prefix))
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider", lambda *_a, **_kw: (True, "CPU")
    )
    monkeypatch.setattr(
        "daecore.inference.hardware.inspect_runtime_identity",
        lambda *_a: ("cpu", "test-runtime"),
    )
    calls = []

    def prepare_models(args, *, config_override, connected, memory_wait, on_failure):
        calls.append(config_override)
        assert args.config is None
        assert connected is True
        assert memory_wait.seconds is not None, 'an unattended setup must end its wait for memory by itself'
        if isinstance(command_result, Exception):
            raise command_result
        return command_result

    intent = replace(
        options(project),
        commands=replace(unreachable_install_commands(), prepare_models=prepare_models),
        skip=frozenset({"setup", "refresh", "doctor"}),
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


def _device(monkeypatch, *, installed_gib, free_gib):
    """A device with this much memory, beside models that need 1.9 GiB of it."""
    from daecore.inference.model_preparation import MemoryNeed

    need = MemoryNeed(needed_bytes=1900 << 20, installed_bytes=int(installed_gib * 2**30),
                      free_bytes=int(free_gib * 2**30))
    monkeypatch.setattr('daecore.inference.model_preparation.processor_memory_need', lambda *_a: need)


def _plan(project, install_commands):
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(replace(options(project), commands=install_commands['commands']), flow=flow)
        plan.close()
        return plan


def test_a_device_with_less_memory_than_the_models_need_is_refused_before_any_download(
    project, install_commands, monkeypatch, capsys
):
    from daecore.setup.bootstrap.types import InstallPreparationError

    _device(monkeypatch, installed_gib=1.0, free_gib=0.5)
    with pytest.raises(InstallPreparationError):
        _plan(project, install_commands)
    refusal = capsys.readouterr().err
    assert "does not have enough memory for Daecore's models" in refusal
    assert 'this device has 1.0 GiB' in refusal
    assert install_commands['calls'] == []
    assert not (home() / "daecore.toml").exists()


def test_low_free_memory_warns_before_the_download_and_still_plans(project, install_commands, monkeypatch, capsys):
    _device(monkeypatch, installed_gib=8.0, free_gib=1.0)
    plan = _plan(project, install_commands)
    assert plan.model_memory.low_now and not plan.model_memory.device_too_small
    shown = capsys.readouterr().out
    assert 'Free memory is low for the model check' in shown
    assert '1.0 GiB is free now; setup waits for memory at the check' in shown
    assert 'fix: close other programs that use memory' in shown


def test_enough_free_memory_plans_without_a_warning(project, install_commands, monkeypatch, capsys):
    _device(monkeypatch, installed_gib=16.0, free_gib=8.0)
    plan = _plan(project, install_commands)
    assert not plan.model_memory.low_now
    assert 'Free memory is low' not in capsys.readouterr().out


def test_a_failed_model_check_puts_its_cause_and_fix_on_the_receipt(project, monkeypatch):
    # The closing fix addresses the cause, not only the command to run again.
    import sys

    from daecore.inference.model_preparation import PREPARE_FAILED, RolePrepareOutcome
    from daecore.setup.bootstrap.receipt import render_completion
    monkeypatch.setattr('daecore.daemon.runtime.current_target', lambda: Path(sys.prefix))
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider", lambda *_a, **_kw: (True, "CPU")
    )
    monkeypatch.setattr(
        "daecore.inference.hardware.inspect_runtime_identity",
        lambda *_a: ("cpu", "test-runtime"),
    )

    def prepare_models(args, *, config_override, connected, memory_wait, on_failure):
        on_failure(RolePrepareOutcome('reranker', PREPARE_FAILED, 'not enough free memory: needs 432 MiB, 325 MiB free',
                                      remedy='close other programs that use memory'))
        return 1

    intent = replace(
        options(project),
        commands=replace(unreachable_install_commands(), prepare_models=prepare_models),
        skip=frozenset({"refresh", "doctor"}),
    )
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(intent, flow=flow)
        try:
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    models = next(step for step in result.steps if step.name == "models")
    assert (models.status, models.note) == ("failed", "not enough free memory: needs 432 MiB, 325 MiB free")
    assert result.readiness.retry_command == (
        "close other programs that use memory, then run daecore setup --skip doctor --skip refresh --host codex --yes")
    screen = io.StringIO()
    render_completion(plan, result, stream=screen, home=project)
    lines = [line.strip() for line in screen.getvalue().splitlines()]
    assert any("Models" in line and line.endswith("not enough free memory: needs 432 MiB, 325 MiB free")
               for line in lines), lines
    assert "fix: " + result.readiness.retry_command in lines


@pytest.mark.parametrize(("yes", "terminal", "proven", "bounded"), [
    (False, True, False, False),
    (False, False, False, True),
    (True, True, False, True),
    (False, True, True, True),
])
def test_only_a_person_at_the_terminal_gets_a_model_wait_without_a_limit(
    project, monkeypatch, yes, terminal, proven, bounded,
):
    # Someone watching can stop a wait for memory; an unattended run must end by itself. So must a later
    # setup, whose models passed before: its running service can hold the memory, which waiting never frees.
    import sys
    monkeypatch.setattr('daecore.daemon.runtime.current_target', lambda: Path(sys.prefix))
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider", lambda *_a, **_kw: (True, "CPU")
    )
    monkeypatch.setattr(
        "daecore.inference.hardware.inspect_runtime_identity",
        lambda *_a: ("cpu", "test-runtime"),
    )
    waits = []

    def prepare_models(args, *, config_override, connected, memory_wait, on_failure):
        waits.append(memory_wait)
        return 0

    intent = replace(
        options(project),
        commands=replace(unreachable_install_commands(), prepare_models=prepare_models),
        skip=frozenset({"setup", "refresh", "doctor"}),
    )
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(intent, flow=flow)
        try:
            monkeypatch.setattr(sys.stdin, 'isatty', lambda: terminal, raising=False)
            install.apply_install(replace(plan, options=replace(plan.options, yes=yes), models_proven=proven),
                                  flow=flow)
        finally:
            plan.close()
    assert [wait.seconds is not None for wait in waits] == [bounded]
