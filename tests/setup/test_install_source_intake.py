"""Workspace approval and native consent through the installer interface."""

from __future__ import annotations

import io
from dataclasses import replace
from pathlib import Path

import pytest

from daecore import term
from daecore.memory.native_import import NativeImportReport, NativeMemorySource, SkippedItem
from daecore.setup import install
from daecore.setup.install.types import InstallOptions
from tests._helpers.install_commands import unreachable_install_commands


def options(project):
    return InstallOptions(
        skip=frozenset({"models", "refresh", "doctor"}),
        yes=True,
        refresh_templates=False,
        project_root=project,
        host=("codex",),
        commands=unreachable_install_commands(),
        allow_editable_runtime=True,
        confirm_detected=True,
    )


@pytest.fixture
def native_source(install_project, monkeypatch):
    root = Path.home() / ".codex" / "memories"
    root.mkdir()
    source = NativeMemorySource(kind="codex", path=root, files=(), consent_key="imported:codex")
    monkeypatch.setattr(
        "daecore.memory.native_import.discover_native_memory_sources", lambda **_kw: [source]
    )
    return source


def test_failed_workspace_preflight_blocks_native_consent(
    apply_install_plan,
    install_project,
    install_commands,
    native_source,
    monkeypatch,
):
    from daecore.memory.consent import consent_state

    (install_project / "daecore.toml").write_text("unsupported repository policy")
    monkeypatch.setattr(
        "daecore.sync.consent.grant_install_sources",
        lambda *_a, **_kw: pytest.fail("invalid workspace reached consent"),
    )
    monkeypatch.setattr(
        "daecore.memory.native_import.import_native_memory_sources",
        lambda *_a, **_kw: pytest.fail("invalid workspace reached import"),
    )
    plan, result = apply_install_plan(confirm_detected=True)
    assert plan.workspace_intake.status == "error"
    assert result.exit_code == 1
    assert native_source.consent_key not in consent_state()


def test_failed_consent_never_imports_a_new_source(
    apply_install_plan,
    install_commands,
    native_source,
    monkeypatch,
):
    def fail_grant(*_args, **_kwargs):
        raise OSError("consent unavailable")

    monkeypatch.setattr("daecore.sync.consent.grant_install_sources", fail_grant)
    monkeypatch.setattr(
        "daecore.memory.native_import.import_native_memory_sources",
        lambda *_a, **_kw: pytest.fail("unconsented source was imported"),
    )
    _, result = apply_install_plan(confirm_detected=True)
    native = next(step for step in result.steps if step.name == "native-memory")
    assert result.exit_code == 1
    assert native.status == "failed"
    assert "consent unavailable" in native.note


def test_empty_workspace_is_registered_without_planning_a_refresh(
    apply_install_plan, install_commands
):
    from daecore.workspace.registry import load_registry

    plan, result = apply_install_plan()
    assert plan.workspace_intake.indexable is False
    assert plan.refresh.workspace_id is None
    assert load_registry().get(plan.workspace_intake.entry.workspace_id) is not None
    assert "refresh" not in [call[0] for call in install_commands["calls"]]
    assert result.exit_code == 0


def test_repeated_install_of_an_empty_workspace_remains_memory_ready(
    apply_install_plan, install_commands
):
    from mcp import types

    from daecore.health_readiness import HEALTH_READINESS_META_KEY, HealthReadiness

    install_commands["health"] = types.CallToolResult(
        content=[],
        _meta={HEALTH_READINESS_META_KEY: HealthReadiness("ready", "missing", 0).as_metadata()},
    )
    _, first = apply_install_plan()
    _, second = apply_install_plan()
    assert first.exit_code == 0 and first.readiness.status == "memory-ready"
    assert second.exit_code == 0 and second.readiness.status == "memory-ready", second.readiness


def test_repository_policy_arriving_after_approval_refuses_intake(install_project):
    from daecore.workspace.registry import load_registry

    leftover = install_project / "daecore.toml"
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(options(install_project), flow=flow)
        try:
            assert plan.workspace_intake.status == "register"
            leftover.write_bytes(b"operator added this after approval")
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 1
    assert load_registry().get(plan.workspace_intake.entry.workspace_id) is None
    assert leftover.read_bytes() == b"operator added this after approval"


def test_confirm_detected_never_reconnects_explicitly_disconnected_consent(
    install_project,
    native_source,
):
    from daecore.sync.consent import apply_disconnect, grant_install_sources, plan_disconnect

    grant_install_sources([native_source])
    assert apply_disconnect(plan_disconnect("codex")).lifecycle == "disconnected"
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(options(install_project), flow=flow)
        try:
            assert plan.native_memory.discovered == (native_source,)
            assert plan.native_memory.selected == ()
            assert plan.native_memory.newly_selected == ()
        finally:
            plan.close()


def test_native_refresh_leaves_unchanged_receipts_and_unscanned_routes_alone(
    apply_install_plan,
    install_project,
    install_commands,
    native_source,
    monkeypatch,
):
    calls = []

    def import_sources(root, sources, **kwargs):
        calls.append((root, sources, kwargs))
        return NativeImportReport()

    monkeypatch.setattr("daecore.memory.native_import.import_native_memory_sources", import_sources)
    _, result = apply_install_plan(confirm_detected=True)
    assert result.exit_code == 0, result.readiness
    assert calls == [
        (install_project, [native_source], {"touch_unchanged": False, "complete_source_set": False})
    ]


def test_an_item_too_large_to_mirror_warns_without_failing_installation(
    apply_install_plan,
    install_commands,
    native_source,
    monkeypatch,
    capsys,
):
    skipped = SkippedItem(native_source.path / "raw_memories.md", "over the 16777216-byte limit for one file")
    monkeypatch.setattr(
        "daecore.memory.native_import.import_native_memory_sources",
        lambda *_a, **_kw: NativeImportReport(skipped=[skipped]),
    )
    _, result = apply_install_plan(confirm_detected=True)
    native = next(step for step in result.steps if step.name == "native-memory")
    assert result.exit_code == 0, result.readiness
    assert native.note == "selected native-memory sources imported"
    err = capsys.readouterr().err
    assert "skipped" in err and "raw_memories.md" in err


@pytest.mark.parametrize("cancel", [False, True])
def test_source_picker_freezes_only_the_selection_and_cancellation_stops_preparation(
    install_project,
    native_source,
    monkeypatch,
    cancel,
):
    import sys
    from types import SimpleNamespace

    from daecore.memory.consent import consent_state

    captured = {}

    def checkbox(message, **kwargs):
        captured.update(message=message, **kwargs)
        return SimpleNamespace(ask=lambda: None if cancel else [native_source])

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("questionary.checkbox", checkbox)
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        chosen = replace(options(install_project), yes=False, confirm_detected=False)
        if cancel:
            with pytest.raises(KeyboardInterrupt):
                install.prepare_install(chosen, flow=flow)
        else:
            plan = install.prepare_install(chosen, flow=flow)
            try:
                assert plan.native_memory.selected == (native_source,)
                assert plan.native_memory.newly_selected == (native_source,)
            finally:
                plan.close()
    assert consent_state() == {}
    assert captured["message"] == "Select native memory sources:"
    assert captured["instruction"] == "↑↓ move  ·  space toggle  ·  enter confirm"
    assert [style for style, _text in captured["choices"][0].title] == [
        "class:choice-name",
        "class:choice-meta",
        "class:choice-detail",
    ]
    rules = dict(captured["style"].style_rules)
    assert "bg:" not in rules["selected"] and "noreverse" in rules["selected"]


def test_preparation_preserves_a_rejected_repository_policy_file(install_project):
    leftover = install_project / "daecore.toml"
    leftover.write_bytes(b"not valid TOML [[[\n")
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(options(install_project), flow=flow)
        try:
            assert plan.workspace_intake.status == "error"
            assert (
                "repository-local source configuration is no longer read"
                in plan.workspace_intake.detail
            )
        finally:
            plan.close()
    assert leftover.read_bytes() == b"not valid TOML [[[\n"
    assert not list(install_project.glob("*.malformed.*"))


def test_an_already_registered_workspace_never_reimports_repository_policy(
    install_project, apply_install_plan, install_commands
):
    _, result = apply_install_plan()
    assert result.exit_code == 0
    (install_project / "daecore.toml").write_bytes(b"{ not TOML")
    (install_project / ".daecoreignore").write_bytes(b"\xff")
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(options(install_project), flow=flow)
        try:
            assert plan.workspace_intake.status == "already-registered"
        finally:
            plan.close()
