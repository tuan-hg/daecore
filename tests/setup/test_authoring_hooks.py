"""Owned attribution hooks preserve host settings and survive runtime changes."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from daecore import relay
from daecore.setup import render as rendering
from daecore.setup import template_root
from daecore.setup.hosts import host_integration
from daecore.setup.merge.json_patch import JsonPatchEngine
from daecore.setup.merge.types import MergeAction, SetupError
from tests.relay.test_authoring import hook_payload


def rendered_codex_hook_command():
    import tomllib

    params = rendering.build_render_params(daecore_version='0.2.0')
    template = (template_root() / 'codex/config.toml.patch').read_text(encoding='utf-8')
    config = tomllib.loads(rendering.render(template, params))
    return config['hooks']['PreToolUse'][0]['hooks'][0]['command']


def test_claude_hook_setup_refresh_and_removal_preserve_user_hooks():
    host, directory = 'claude', 'claude-code'
    params = rendering.build_render_params(daecore_version='0.2.0')
    raw = (template_root() / directory / 'authoring.json.patch').read_text(encoding='utf-8')
    rendered = rendering.render(raw, params)
    assert rendering.references_stable_relay(rendered)
    template = json.loads(rendered)
    matcher = template['patches'][0]['value']['matcher']
    import re

    from daecore.memory.canonical.retry_outcomes import MUTATION_TOOLS
    assert all(re.fullmatch(matcher, 'mcp__daecore__' + name) for name in MUTATION_TOOLS)
    assert not re.fullmatch(matcher, 'mcp__daecore__recall')
    assert not re.fullmatch(matcher, 'mcp__other__remember')
    user_hook = {'matcher': 'Bash', 'hooks': [{'type': 'command', 'command': 'custom-user-guard'}]}
    existing = json.dumps({'hooks': {'PreToolUse': [user_hook]}, 'unrelated': {'keep': True}})
    engine = JsonPatchEngine()
    plan = engine.plan(existing, rendered, '0.2.0', template_hash='test-template')
    document = json.loads(plan.payload)
    assert document['hooks']['PreToolUse'][0] == user_hook
    assert document['unrelated'] == {'keep': True}
    assert len(document['hooks']['PreToolUse']) == 2
    refreshed = engine.plan(plan.payload, rendered, '0.2.0', template_hash='test-template')
    assert refreshed.action is MergeAction.NOOP
    artifact = next(row for row in host_integration(host).artifacts if row.template.endswith('authoring.json.patch'))
    removal = {'patches': [{
        'op': 'remove-by-sentinel', 'path': artifact.removal.json_paths[0],
        'sentinel': artifact.removal.sentinels[0],
        'value': template['patches'][0]['value'],
    }]}
    removed = engine.plan(plan.payload, json.dumps(removal), '0.2.0', template_hash='removal')
    assert json.loads(removed.payload)['hooks']['PreToolUse'] == [user_hook]


@pytest.mark.parametrize('formatting', ['', '\n', '\n# formatter spacing\n\n'])
@pytest.mark.parametrize('header', ['[[hooks.PreToolUse]]', '[[hooks."PreToolUse"]]', "[[ hooks . 'PreToolUse' ]] "])
def test_codex_inline_hook_owns_one_array_group_and_preserves_user_groups(formatting, header):
    import re
    import tomllib

    from daecore.memory.canonical.retry_outcomes import MUTATION_TOOLS
    from daecore.setup.merge.toml_block import TomlBlockEngine

    params = rendering.build_render_params(daecore_version='0.2.0')
    template = rendering.render(
        (template_root() / 'codex/config.toml.patch').read_text(encoding='utf-8'), params,
    )
    user = ('[[hooks.PreToolUse]]\nmatcher = "Bash"\n'
            '[[hooks.PreToolUse.hooks]]\ntype = "command"\ncommand = "user-guard"\n')
    engine = TomlBlockEngine()
    plan = engine.plan(user, template, '0.2.0', template_hash='12345678')
    doc = tomllib.loads(plan.payload)
    groups = doc['hooks']['PreToolUse']
    assert len(groups) == 2
    assert groups[0] == tomllib.loads(user)['hooks']['PreToolUse'][0]
    matcher = groups[1]['matcher']
    assert all(re.fullmatch(matcher, 'mcp__daecore__' + name) for name in MUTATION_TOOLS)
    assert not re.fullmatch(matcher, 'mcp__other__remember')
    assert not re.fullmatch(matcher, 'mcp__daecore__recall')
    assert set(groups[1]) == {'matcher', 'hooks'}
    assert set(groups[1]['hooks'][0]) == {'type', 'command', 'timeout'}
    assert rendering.references_stable_relay(template)
    # A following group must neither be swallowed during refresh nor deleted.
    after = plan.payload + '\n' + user.replace('Bash', 'Read').replace('user-guard', 'read-guard')
    refreshed = engine.plan(after, template, '0.2.0', template_hash='12345678')
    assert refreshed.action is MergeAction.NOOP
    changed = engine.plan(after, template.replace('timeout = 5', 'timeout = 6'),
                          '0.2.0', template_hash='87654321')
    assert changed.action is MergeAction.STALE_REFRESH
    updated = tomllib.loads(changed.payload)['hooks']['PreToolUse']
    assert [group['matcher'] for group in updated] == ['Bash', matcher, 'Read']
    assert updated[1]['hooks'][0]['timeout'] == 6
    customized = engine.plan(after.replace('timeout = 5', 'timeout = 8'), template,
                            '0.2.0', template_hash='12345678')
    assert customized.action is MergeAction.CUSTOMIZED
    formatted = after.replace('[[hooks.PreToolUse.hooks]]', formatting + '[[hooks.PreToolUse.hooks]]')
    formatted = formatted.replace('[[hooks.PreToolUse]]', header)
    refreshed = engine.plan(formatted, template, '0.2.0', template_hash='12345678')
    edited = formatting or header != '[[hooks.PreToolUse]]'
    assert refreshed.action is (MergeAction.CUSTOMIZED if edited else MergeAction.NOOP)
    if edited:
        # Even an explicitly accepted refresh cannot duplicate its command.
        refreshed_groups = tomllib.loads(refreshed.payload)['hooks']['PreToolUse']
        assert refreshed_groups == [groups[0], groups[1], updated[2]]
    artifact = next(row for row in host_integration('codex').artifacts if row.kind == 'toml-block')
    removed, did_remove = engine.remove(formatted, list(artifact.removal.sentinels))
    assert did_remove
    assert tomllib.loads(removed) == {'hooks': {'PreToolUse': [groups[0], updated[2]]}}
    assert engine.remove(removed, list(artifact.removal.sentinels)) == (removed, False)


def test_owned_array_stops_before_a_user_table_with_a_quoted_bracket_key():
    from daecore.setup.merge.toml_block import TomlBlockEngine

    owned = '# _daecore_owned: codex.hooks.authoring@1\n[[hooks.PreToolUse]]\nmatcher="mcp"\n'
    user = '\n# Preserve user table\n[other."has]bracket"]\nvalue=true\n'
    removed, _ = TomlBlockEngine().remove(owned + user, ['codex.hooks.authoring@1'])
    assert removed.strip() == user.strip()


def test_rendered_hook_command_runs_with_piped_unicode_input_without_daemon(monkeypatch):
    # Use the actual native-free source script as the temporary stable target.
    monkeypatch.setattr(rendering, 'relay_script_path', lambda: Path(relay.__file__))
    monkeypatch.setattr(rendering, '_base_python_executable', lambda: sys.executable)
    command = rendered_codex_hook_command()
    completed = subprocess.run(command, shell=True, input=json.dumps(hook_payload(), ensure_ascii=False),
                               text=True, encoding='utf-8', capture_output=True, timeout=5)
    assert completed.returncode == 0, completed.stderr
    assert not completed.stderr
    result = json.loads(completed.stdout)['hookSpecificOutput']['updatedInput']
    assert result['content'] == 'Keep café receipts.'
    assert result['__daecore_authoring']['report']['model'] == 'gpt-6-astra'


def test_compound_hook_ownership_does_not_expand_ordinary_mcp_table_ownership():
    import tomllib

    from daecore.setup.merge.toml_block import TomlBlockEngine

    template = '# _daecore_owned: codex.mcp_servers.daecore@1\n[mcp_servers.daecore]\ncommand = "python"\n'
    user_child = '\n# User tool policy\n[mcp_servers.daecore.tools.custom]\napproval_mode = "approve"\n'
    engine = TomlBlockEngine()
    installed = engine.plan(None, template, '0.2.0', template_hash='12345678').payload + user_child
    assert engine.plan(installed, template, '0.2.0', template_hash='12345678').action is MergeAction.NOOP
    refreshed = engine.plan(installed, template.replace('python', 'python3'),
                            '0.2.0', template_hash='87654321')
    assert refreshed.action is MergeAction.STALE_REFRESH
    assert user_child in refreshed.payload
    assert tomllib.loads(refreshed.payload)['mcp_servers']['daecore']['tools']['custom'] == {
        'approval_mode': 'approve',
    }


def test_existing_inline_user_hook_array_is_refused_without_overwriting(tmp_path):
    from daecore.setup.merge.toml_block import TomlBlockEngine

    params = rendering.build_render_params(daecore_version='0.2.0')
    template = rendering.render(
        (template_root() / 'codex/config.toml.patch').read_text(encoding='utf-8'), params,
    )
    original = ('[hooks]\nPreToolUse = [{ matcher="Bash", '
                'hooks=[{type="command",command="user-guard"}] }]\n')
    target = tmp_path / 'config.toml'
    target.write_text(original, encoding='utf-8')
    engine = TomlBlockEngine()
    with pytest.raises(SetupError, match='Generated TOML failed validation'):
        engine.apply(target, engine.plan(target.read_text(encoding='utf-8'), template,
                                         '0.2.0', template_hash='12345678'))
    assert target.read_text(encoding='utf-8') == original


@pytest.mark.parametrize('exists', [True, False], ids=['older-relay', 'missing-relay'])
def test_rendered_hook_after_rollback_does_not_launch_an_old_relay(monkeypatch, tmp_path, exists):
    path = tmp_path / 'older relay.py'
    if exists:
        path.write_text("if __name__ == '__main__':\n    raise RuntimeError('old pump must not start')\n")
    monkeypatch.setattr(rendering, 'relay_script_path', lambda: path)
    monkeypatch.setattr(rendering, '_base_python_executable', lambda: sys.executable)
    # A host's working directory must not become part of the bootstrap's
    # stdlib import path, including when a project deliberately shadows it.
    (tmp_path / 'pathlib.py').write_text("raise RuntimeError('workspace import must not run')\n")
    completed = subprocess.run(rendered_codex_hook_command(), shell=True,
                               input=json.dumps(hook_payload()), text=True, encoding='utf-8',
                               capture_output=True, timeout=5, cwd=tmp_path)
    assert completed.returncode == 0 and not completed.stderr
    assert json.loads(completed.stdout) == {}
