"""End-to-end behaviour of the user-scoped host integration.

One fully isolated user environment (home plus host-home overrides)
drives the real planner, the real apply boundary, and the real uninstaller.
These tests own the observable filesystem contract: which files land where,
what the model actually reads in them, what a second run does, what an
unowned or edited file does to the run, and what survives removal.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from daecore.agent_use.constitution import (
    constitution_identity,
    render_constitution,
)
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore.paths import program_connection_path
from daecore.setup import render as render_mod
from daecore.setup.execute import apply_plans
from daecore.setup.hosts import HOST_KEYS
from daecore.setup.merge.json_patch import JsonPatchEngine
from daecore.setup.merge.types import MergeAction
from daecore.setup.plan import build_plan
from daecore.setup.render import build_render_params
from daecore.setup.uninstall import apply_uninstall, build_uninstall_plan

HERMES_CONFIG = b'# Hermes configuration\nmodel:\n  default: example/model\n  \n  context_length: null\n'
HERMES_SOUL = b'# Persona\n\nBe direct.\n'


@pytest.fixture
def user_env(tmp_path, monkeypatch, relay_renderer) -> dict[str, Path]:
    """An isolated user environment with every host root redirected."""
    home = tmp_path / 'home'
    claude_home = tmp_path / 'claude'
    codex_home = tmp_path / 'codex'
    copilot_home = tmp_path / 'copilot'
    hermes_home = tmp_path / 'hermes'
    home.mkdir()
    # Hermes creates these two files itself; setup only ever edits them.
    hermes_home.mkdir()
    (hermes_home / 'config.yaml').write_bytes(HERMES_CONFIG)
    (hermes_home / 'SOUL.md').write_bytes(HERMES_SOUL)
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.setenv('APPDATA', str(home / 'AppData' / 'Roaming'))
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(claude_home))
    monkeypatch.setenv('CODEX_HOME', str(codex_home))
    monkeypatch.setenv('COPILOT_HOME', str(copilot_home))
    monkeypatch.setenv('HERMES_HOME', str(hermes_home))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'daecore-home'))
    # The relay fixture pins the base interpreter independently of this venv.
    monkeypatch.setattr(render_mod, 'find_executable', lambda name: f'C:/bin/{name}.exe')
    return {
        'home': home,
        'claude': claude_home,
        'codex': codex_home,
        'copilot': copilot_home,
        'hermes': hermes_home,
    }


def _expected_targets(env: dict[str, Path]) -> set[Path]:
    home = env['home']
    claude, codex, copilot = env['claude'], env['codex'], env['copilot']
    return {
        program_connection_path(),
        claude / 'rules' / 'daecore-continuity.md',
        claude / '.claude.json',
        home / '.cursor' / 'hooks' / 'daecore-continuity.js',
        home / '.cursor' / 'hooks.json',
        home / '.cursor' / 'mcp.json',
        home / '.cursor' / 'rules' / 'daecore-continuity.md',
        codex / 'AGENTS.md',
        codex / 'config.toml',
        copilot / 'instructions' / 'daecore-continuity.instructions.md',
        copilot / 'mcp-config.json',
        home / '.copilot' / 'mcp-config.json',
        home / '.config/opencode/daecore-continuity.md',
        home / '.config/opencode/opencode.json',
        home / '.gemini/config/mcp_config.json',
        home / '.gemini/config/rules/daecore-continuity.md',
        home / '.devin/rules/daecore-continuity.md',
        (home / 'AppData/Roaming' if os.name == 'nt' else home / '.config') / 'devin/mcp_config.json',
        *(home / '.gemini/config/skills/daecore-management' / relative
          for relative in ('SKILL.md', 'references/connect-any-host.md', 'references/maintain.md', 'references/diagnose.md')),
        home / '.agents/skills/daecore-management/SKILL.md',
        home / '.agents/skills/daecore-management/references/connect-any-host.md',
        home / '.agents/skills/daecore-management/references/maintain.md',
        home / '.agents/skills/daecore-management/references/diagnose.md',
        *(copilot / 'skills/daecore-management' / relative
          for relative in ('SKILL.md', 'references/connect-any-host.md', 'references/maintain.md', 'references/diagnose.md')),
        claude / 'skills/daecore-management/SKILL.md',
        claude / 'skills/daecore-management/references/connect-any-host.md',
        claude / 'skills/daecore-management/references/maintain.md',
        claude / 'skills/daecore-management/references/diagnose.md',
        env['hermes'] / 'SOUL.md',
        env['hermes'] / 'config.yaml',
        *(env['hermes'] / 'skills/daecore-management' / relative
          for relative in ('SKILL.md', 'references/connect-any-host.md', 'references/maintain.md', 'references/diagnose.md')),
    }


def _markdown_targets(env: dict[str, Path]) -> list[Path]:
    return [
        env['claude'] / 'rules' / 'daecore-continuity.md',
        env['codex'] / 'AGENTS.md',
        env['copilot'] / 'instructions' / 'daecore-continuity.instructions.md',
    ]


def _plan():
    return build_plan(
        enabled_hosts=dict.fromkeys(HOST_KEYS, True),
        render_params=build_render_params(daecore_version='0.0.0-test'),
    )


@contextmanager
def _setup_authority():
    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield


@contextmanager
def _uninstall_authority():
    with operation_scope('daecore.cli.uninstall.system', initiator=Initiator.CLI):
        yield


def _install(*, skip_customized: bool = True):
    plans = _plan()
    with _setup_authority():
        return plans, apply_plans(plans, skip_customized=skip_customized)


def _actions(plans) -> dict[Path, MergeAction]:
    return {
        item.target_path: item.merge_plan.action
        for host_plan in plans
        if host_plan.enabled
        for item in host_plan.items
    }


def _statuses(report) -> dict[Path, str]:
    return {outcome.item.target_path: outcome.status for outcome in report.outcomes}


def test_fresh_apply_writes_every_user_scoped_target(user_env):
    _plans, report = _install()

    assert report.failed == 0
    assert _statuses(report).keys() == _expected_targets(user_env)
    assert set(_statuses(report).values()) == {'written'}
    for target in _expected_targets(user_env):
        assert target.is_file(), target


def test_every_markdown_surface_carries_the_constitution_and_its_identity(user_env):
    """The three instruction surfaces install one text, and the version+digest
    identity travels inside it — a rendering without the identity line cannot
    be recognised as current at the model-visible boundary."""
    _install()

    for target in _markdown_targets(user_env):
        text = target.read_text(encoding='utf-8')
        assert render_constitution().strip() in text, target
        assert constitution_identity() in text, target
        assert '<!-- daecore-setup:begin section=daecore-continuity -->' in text, target


def test_cursor_hook_entry_commands_the_script_installed_under_the_host_root(
    user_env,
):
    """Cursor's only user-scoped model-visible channel is the sessionStart
    hook, so the registered entry must invoke the exact script setup wrote."""
    _install()
    script = user_env['home'] / '.cursor' / 'hooks' / 'daecore-continuity.js'
    hooks = json.loads(
        (user_env['home'] / '.cursor' / 'hooks.json').read_text(encoding='utf-8')
    )

    assert hooks['version'] == 1
    entries = hooks['hooks']['sessionStart']
    owned = [e for e in entries if e.get('_daecore_owned') == 'cursor.hooks.continuity@1']
    assert len(owned) == 1
    assert owned[0]['type'] == 'command'
    assert script.as_posix() in owned[0]['command']
    assert owned[0]['command'].startswith('node ')
    # The baked-in constitution is what the hook emits; it must not depend on
    # a running daemon, CLI, or network to reach the model.
    baked = json.dumps(render_constitution(), ensure_ascii=False)
    assert baked in script.read_text(encoding='utf-8')


def test_replanning_a_current_install_is_wholly_noop(user_env):
    _install()

    replanned = _plan()

    assert set(_actions(replanned).values()) == {MergeAction.NOOP}


def test_unowned_file_at_the_hook_path_blocks_only_that_target(user_env):
    """Per-item orphan refusal: a foreign script at an owned path must never
    be overwritten, and must not cost the other eight hosts their install."""
    script = user_env['home'] / '.cursor' / 'hooks' / 'daecore-continuity.js'
    script.parent.mkdir(parents=True)
    script.write_text("// somebody else's hook\n", encoding='utf-8')

    plans, report = _install()

    assert _actions(plans)[script] is MergeAction.ORPHAN_FILE_NO_MARKER
    statuses = _statuses(report)
    assert statuses.pop(script) == 'skipped'
    assert set(statuses.values()) == {'written'}
    assert script.read_text(encoding='utf-8') == "// somebody else's hook\n"


def test_unowned_same_name_mcp_entry_is_refused_and_preserved(user_env):
    """A key named ``daecore`` is not ownership proof by itself; even a forced
    refresh leaves it alone."""
    target = user_env['claude'] / '.claude.json'
    target.parent.mkdir(parents=True)
    foreign = {
        'mcpServers': {
            'daecore': {'command': 'somebody-elses-daecore', 'args': ['--safe']},
        },
    }
    target.write_text(json.dumps(foreign, indent=2), encoding='utf-8')
    before = target.read_bytes()

    plans, report = _install(skip_customized=False)

    assert _actions(plans)[target] is MergeAction.ORPHAN_FILE_NO_MARKER
    assert _statuses(report)[target] == 'skipped'
    assert target.read_bytes() == before


def test_template_upgrade_restores_an_edited_owned_json_key():
    def patch(command: str) -> str:
        return json.dumps({'patches': [{
            'op': 'upsert-by-key',
            'path': '/mcpServers/daecore',
            'sentinel': 'test.mcp.daecore@1',
            'value': {
                '_daecore_owned': 'test.mcp.daecore@1',
                'command': command,
            },
        }]})

    engine = JsonPatchEngine()
    installed = engine.plan(
        None, patch('old-command'), '1', template_hash='old-template',
    ).payload
    document = json.loads(installed)
    document['mcpServers']['daecore']['command'] = 'operator-edit'

    upgraded = engine.plan(
        json.dumps(document),
        patch('new-command'),
        '2',
        template_hash='new-template',
    )

    assert upgraded.action is MergeAction.STALE_REFRESH and 'restoring' in upgraded.rationale
    assert json.loads(upgraded.payload)['mcpServers']['daecore']['command'] == 'new-command'


def test_uninstall_accepts_a_host_stripped_marker_only_with_hash_proof(user_env):
    """Hosts may strip nested sentinels; the root content hash then owns the key."""
    _install()
    target = user_env['claude'] / '.claude.json'
    doc = json.loads(target.read_text(encoding='utf-8'))
    del doc['mcpServers']['daecore']['_daecore_owned']
    target.write_text(json.dumps(doc, indent=2), encoding='utf-8')

    with _uninstall_authority():
        reports = apply_uninstall(build_uninstall_plan(), dry_run=False)

    report = next(item for item in reports if item.item.target_path == target)
    assert report.status == 'removed'
    assert not target.exists()


def test_edited_owned_section_is_restored_by_a_normal_run(user_env):
    """Everything inside Daecore's markers is Daecore's to maintain, so a normal
    run puts back an operator edit made there."""
    _install()
    agents = user_env['codex'] / 'AGENTS.md'
    agents.write_text(
        agents.read_text(encoding='utf-8').replace(
            'Daecore is your durable memory',
            'Daecore is your operator-edited durable memory',
        ),
        encoding='utf-8',
    )
    edited = agents.read_bytes()

    plans, report = _install()

    assert _actions(plans)[agents] is MergeAction.STALE_REFRESH
    assert _statuses(report)[agents] == 'written'
    assert agents.read_bytes() != edited
    assert 'operator-edited' not in agents.read_text(encoding='utf-8')


def test_uninstall_unwinds_every_target_and_keeps_seeded_user_prose(user_env):
    codex_home = user_env['codex']
    codex_home.mkdir(parents=True)
    (codex_home / 'AGENTS.md').write_text(
        '# My Codex rules\n\nAlways run the linter.\n', encoding='utf-8',
    )
    cursor_mcp = user_env['home'] / '.cursor' / 'mcp.json'
    cursor_mcp.parent.mkdir(parents=True)
    cursor_mcp.write_text(
        json.dumps({'mcpServers': {'other': {'command': 'other-tool'}}}),
        encoding='utf-8',
    )
    _install()

    with _uninstall_authority():
        reports = apply_uninstall(build_uninstall_plan(), dry_run=False)

    assert {report.item.target_path for report in reports} == _expected_targets(user_env)
    assert {report.status for report in reports} == {'removed'}
    agents = (codex_home / 'AGENTS.md').read_text(encoding='utf-8')
    assert '# My Codex rules' in agents
    assert 'Always run the linter.' in agents
    assert 'daecore-setup:begin' not in agents
    assert 'daecore-setup-template:' not in agents
    doc = json.loads(cursor_mcp.read_text(encoding='utf-8'))
    assert doc['mcpServers'] == {'other': {'command': 'other-tool'}}
    # Removal must never re-stamp the file it just unwound: leftover
    # `_daecore_setup_*` keys would make every health surface read the file
    # as still managed and report drift after a clean uninstall.
    assert not [key for key in doc if key.startswith('_daecore_setup_')]
    # Hermes's own files stay, as Hermes and the user wrote them.
    assert (user_env['hermes'] / 'config.yaml').read_bytes() == HERMES_CONFIG
    assert (user_env['hermes'] / 'SOUL.md').read_bytes().rstrip() == HERMES_SOUL.rstrip()


def test_uninstall_deletes_wholly_owned_surfaces_instead_of_empty_husks(user_env):
    """Setup created these files outright, so removing the only Daecore
    content in them must remove the file — an empty husk (or a JSON shell of
    stamps and empty containers) reads as leftover wiring."""
    _install()
    wholly_owned = [
        user_env['claude'] / 'rules' / 'daecore-continuity.md',
        user_env['claude'] / '.claude.json',
        user_env['home'] / '.cursor' / 'hooks' / 'daecore-continuity.js',
        user_env['home'] / '.cursor' / 'mcp.json',
        user_env['codex'] / 'AGENTS.md',
        user_env['codex'] / 'config.toml',
        user_env['copilot'] / 'instructions' / 'daecore-continuity.instructions.md',
        user_env['copilot'] / 'mcp-config.json',
        user_env['home'] / '.copilot' / 'mcp-config.json',
    ]
    assert all(path.is_file() for path in wholly_owned)

    with _uninstall_authority():
        apply_uninstall(build_uninstall_plan(), dry_run=False)

    for path in wholly_owned:
        assert not path.exists(), path
    # The one survivor: `hooks.json` keeps its schema scalar (`version: 1`),
    # which removal cannot prove Daecore-authored — but it must come back
    # marker-free, with no daecore entry and no setup stamps.
    hooks_doc = json.loads(
        (user_env['home'] / '.cursor' / 'hooks.json').read_text(encoding='utf-8'),
    )
    assert hooks_doc.get('version') == 1
    assert hooks_doc.get('hooks', {}).get('sessionStart') == []
    assert not [key for key in hooks_doc if key.startswith('_daecore_setup_')]
    assert 'daecore' not in json.dumps(hooks_doc)


def test_setup_after_uninstall_converges_to_a_fresh_install(user_env):
    """Uninstall leaves no residue that changes what a second setup does: the
    re-install writes every target as if the machine were clean, and a third
    plan is all-NOOP."""
    _install()
    with _uninstall_authority():
        apply_uninstall(build_uninstall_plan(), dry_run=False)

    _plans, report = _install()

    assert report.failed == 0
    assert _statuses(report).keys() == _expected_targets(user_env)
    assert set(_statuses(report).values()) == {'written'}
    assert set(_actions(_plan()).values()) == {MergeAction.NOOP}


def test_second_uninstall_over_a_removed_install_changes_nothing(user_env):
    _install()
    with _uninstall_authority():
        apply_uninstall(build_uninstall_plan(), dry_run=False)
        before = {
            path: path.read_bytes()
            for path in _expected_targets(user_env)
            if path.is_file()
        }

        reports = apply_uninstall(build_uninstall_plan(), dry_run=False)

    assert not any(report.status == 'removed' for report in reports)
    assert {
        path: path.read_bytes()
        for path in _expected_targets(user_env)
        if path.is_file()
    } == before
