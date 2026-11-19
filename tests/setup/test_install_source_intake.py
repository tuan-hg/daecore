"""Workspace approval and native consent through the installer interface."""

from __future__ import annotations

import io
from dataclasses import replace
from pathlib import Path

import pytest

from daecore import term
from daecore.memory.native_import import (
    NativeImportReport,
    NativeMemoryFile,
    NativeMemorySource,
    SkippedItem,
)
from daecore.setup import bootstrap as install
from daecore.setup.bootstrap.types import InstallOptions
from tests._helpers.install_commands import unreachable_install_commands


def options(project):
    return InstallOptions(
        skip=frozenset({"models", "refresh", "doctor"}),
        yes=True,
        refresh_templates=False,
        host=("codex",),
        commands=unreachable_install_commands(),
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


@pytest.mark.parametrize('after_approval', [False, True])
def test_launch_directory_policy_is_inert_and_install_never_registers_it(
    install_project, install_commands, monkeypatch, after_approval,
):
    from daecore.workspace.registry import load_registry
    monkeypatch.chdir(install_project)
    policy = install_project / 'daecore.toml'
    ignored = install_project / '.daecoreignore'
    def write_inert_files():
        policy.write_bytes(b'not valid TOML [[[')
        ignored.write_bytes(b'\xff')
    if not after_approval:
        write_inert_files()
    with term.lifecycle('test', stream=io.StringIO()) as flow:
        plan = install.prepare_install(replace(options(install_project), skip=frozenset(),
                                              commands=install_commands['commands']), flow=flow)
        try:
            if after_approval:
                write_inert_files()
            result = install.apply_install(plan, flow=flow)
        finally:
            plan.close()
    assert result.exit_code == 0, result.readiness
    assert load_registry().workspaces == ()
    assert policy.read_bytes() == b'not valid TOML [[['
    assert ignored.read_bytes() == b'\xff'
    assert 'refresh' not in [call[0] for call in install_commands['calls']]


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


@pytest.mark.parametrize('present_route', [False, True])
def test_unavailable_consented_routes_remain_pending_until_a_complete_retry(
    apply_install_plan, corpus, install_commands, present_route,
):
    from daecore.memory.consent import consent_state
    from daecore.memory.native_import import discover_native_memory_sources
    from daecore.sync.consent import grant_install_sources
    from tests._helpers.native_import import _claude_project_dir_name

    directories = [Path.home() / '.claude/projects' / _claude_project_dir_name(root) / 'memory'
                   for root in (corpus, corpus / 'docs')]
    for directory in directories:
        directory.mkdir(parents=True)
    routes = discover_native_memory_sources(include_empty=True)
    assert len(routes) == 2 and len({source.consent_key for source in routes}) == 1
    source = routes[0]
    grant_install_sources(routes)
    unavailable = directories[1:] if present_route else directories
    for directory in unavailable:
        directory.rmdir()
    before = consent_state()[source.consent_key]
    plan, result = apply_install_plan()
    assert {str(item.path) for item in plan.native_memory.selected} == set(before['source_paths'])
    assert any(not item.readable for item in plan.native_memory.selected)
    native = next(step for step in result.steps if step.name == 'native-memory')
    assert native.status == 'failed' and result.exit_code == 1
    after = consent_state()[source.consent_key]
    assert after['source_paths'] == before['source_paths']
    assert after['lifecycle'] == 'pending'
    for directory in unavailable:
        directory.mkdir()
        (directory / 'user_preferences.md').write_text('Prefer concise explanations.')
    _, retry = apply_install_plan()
    assert next(step for step in retry.steps if step.name == 'native-memory').status == 'ok'
    recovered = consent_state()[source.consent_key]
    assert set(recovered['source_paths']) == set(before['source_paths'])
    assert recovered['lifecycle'] == 'current'


def test_memory_discovery_includes_account_projects_outside_the_launch_folder(install_project, monkeypatch):
    monkeypatch.chdir(install_project)
    directories = [Path.home() / '.claude/projects' / encoded / 'memory'
                   for encoded in ('C--work-one', 'D--work-two', 'E--empty')]
    for directory in directories:
        directory.mkdir(parents=True)
    for directory in directories[:2]:
        (directory / 'user_preferences.md').write_text('Prefer concise documentation.')
    with term.lifecycle('test', stream=io.StringIO()) as flow:
        plan = install.prepare_install(options(install_project), flow=flow)
        try:
            assert {source.path for source in plan.native_memory.discovered} == set(directories)
            assert plan.native_memory.selected == plan.native_memory.discovered
        finally:
            plan.close()


def test_native_refresh_uses_the_complete_reviewed_account_census(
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
    plan, result = apply_install_plan(confirm_detected=True)
    assert result.exit_code == 0, result.readiness
    assert calls == [
        (plan.runtime_config.config, [native_source], {"touch_unchanged": False, "complete_source_set": True})
    ]


def test_an_item_too_large_to_mirror_warns_without_failing_installation(
    apply_install_plan,
    install_commands,
    native_source,
    monkeypatch,
    capsys,
):
    skipped = SkippedItem(native_source.path / "MEMORY.md", "over the 16777216-byte limit for one file")
    monkeypatch.setattr(
        "daecore.memory.native_import.import_native_memory_sources",
        lambda *_a, **_kw: NativeImportReport(skipped=[skipped]),
    )
    _, result = apply_install_plan(confirm_detected=True)
    native = next(step for step in result.steps if step.name == "native-memory")
    assert result.exit_code == 0, result.readiness
    assert native.note == "Synced the selected agent memory sources"
    err = capsys.readouterr().err
    assert "Agent memory sync" in err and "skipped" in err and "MEMORY.md" in err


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
        return SimpleNamespace(ask=lambda: None if cancel else [(native_source,)])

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
    assert captured["message"] == "Select agent memory sources to connect:"
    assert captured["instruction"] == "↑↓ move  ·  space toggle  ·  enter confirm"
    assert [style for style, _text in captured["choices"][0].title] == [
        "class:choice-name",
        "class:choice-meta",
        "class:choice-detail",
    ]
    rules = dict(captured["style"].style_rules)
    assert "bg:" not in rules["selected"] and "noreverse" in rules["selected"]


@pytest.fixture
def workspace_source(install_project, monkeypatch):
    root = Path.home() / ".claude" / "projects" / "sample" / "memory"
    root.mkdir(parents=True)
    source = NativeMemorySource(
        kind="claude-code",
        path=root,
        files=(NativeMemoryFile(root / "feedback_rules.md", "feedback_rules.md", "feedback"),),
        consent_key="imported:claude-code:sample",
        workspace_id="ws-sample",
    )
    monkeypatch.setattr(
        "daecore.memory.native_import.discover_native_memory_sources", lambda **_kw: [source]
    )
    return source


def _registry():
    from types import SimpleNamespace

    workspace = SimpleNamespace(workspace_id="ws-sample", display_name="sample")
    return SimpleNamespace(enabled_workspaces=lambda: (workspace,))


def test_an_unticked_workspace_source_never_connects_on_its_own(
    apply_install_plan, workspace_source, monkeypatch
):
    import sys
    from types import SimpleNamespace

    from daecore.memory.consent import consent_state
    from daecore.sync.consent import connect_registered_workspaces

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(
        "questionary.checkbox", lambda *_a, **_kw: SimpleNamespace(ask=lambda: [])
    )

    apply_install_plan(yes=False, confirm_detected=False)

    entry = consent_state()[workspace_source.consent_key]
    assert entry["enabled"] is False and entry["lifecycle"] == "disconnected"
    assert connect_registered_workspaces([workspace_source], _registry()) == ()


def test_a_terminal_without_a_person_decides_nothing_about_a_workspace_source(
    apply_install_plan, workspace_source, monkeypatch
):
    import sys
    from types import SimpleNamespace

    from daecore.memory.consent import consent_state

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))

    apply_install_plan(yes=False, confirm_detected=False)

    assert workspace_source.consent_key not in consent_state()


def test_only_an_answer_counts_as_a_no_when_input_closes_midway(
    apply_install_plan, workspace_source, monkeypatch
):
    import sys
    from dataclasses import replace
    from types import SimpleNamespace

    from daecore import term
    from daecore.memory.consent import consent_state

    other = replace(workspace_source, consent_key="imported:claude-code:other")
    monkeypatch.setattr(
        "daecore.memory.native_import.discover_native_memory_sources",
        lambda **_kw: [workspace_source, other],
    )
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))

    def no_checklist(*_args, **_kwargs):
        raise RuntimeError("this terminal cannot draw a checklist")

    monkeypatch.setattr("questionary.checkbox", no_checklist)
    answers = iter([False])

    def confirm(*_args, **_kwargs):
        for answer in answers:
            return answer
        raise EOFError

    monkeypatch.setattr(term, "confirm", confirm)

    apply_install_plan(yes=False, confirm_detected=False)

    assert set(consent_state()) == {workspace_source.consent_key}


def test_a_no_in_setup_is_reported_when_a_sync_connected_the_source_first(workspace_source):
    from daecore.memory.consent import SourceConsentError, consent_state
    from daecore.sync.consent import connect_registered_workspaces, decline_install_sources

    assert connect_registered_workspaces([workspace_source], _registry())

    with pytest.raises(SourceConsentError, match='daecore sync disconnect'):
        decline_install_sources([workspace_source])
    assert consent_state()[workspace_source.consent_key]["enabled"] is True


def test_an_unattended_setup_decides_nothing_about_a_workspace_source(
    apply_install_plan, workspace_source
):
    from daecore.memory.consent import consent_state
    from daecore.sync.consent import connect_registered_workspaces

    apply_install_plan(yes=True, confirm_detected=False)

    assert consent_state() == {}
    assert connect_registered_workspaces([workspace_source], _registry()) == (
        workspace_source.consent_key,
    )
