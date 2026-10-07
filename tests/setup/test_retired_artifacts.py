"""Entries an earlier version installed leave with the next setup or update.

Each test installs what the earlier template wrote, adds what a host or user
puts beside it, and runs the current planner and executor over the result.
"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from daecore.sentinel.hashing import compute_content_hash
from daecore.setup import render as rendering
from daecore.setup import template_root
from daecore.setup.execute import apply_plans
from daecore.setup.merge.json_patch import JsonPatchEngine
from daecore.setup.merge.toml_block import TomlBlockEngine
from daecore.setup.merge.types import MergeAction
from daecore.setup.plan import build_plan

# The owned blocks an earlier template shipped for per-call model attribution.
_CODEX_HOOK_BLOCK = (
    '\n# _daecore_owned: codex.hooks.authoring@1\n'
    '[[hooks.PreToolUse]]\nmatcher = "^mcp__daecore__(remember|update_citations)$"\n'
    '[[hooks.PreToolUse.hooks]]\ntype = "command"\ncommand = "owned-attribution-hook"\ntimeout = 5\n'
)
_CLAUDE_HOOK_PATCH = json.dumps({'_daecore_setup_version': '0.2.0', 'patches': [{
    'op': 'upsert-by-sentinel', 'path': '/hooks/PreToolUse', 'sentinel': 'claude.hooks.authoring@1',
    'value': {'_daecore_owned': 'claude.hooks.authoring@1', 'matcher': '^mcp__daecore__(remember)$',
              'hooks': [{'type': 'command', 'command': 'owned-attribution-hook', 'timeout': 5}]},
}]})
# Codex writes a per-tool approval table when a user approves a tool for good.
_CODEX_APPROVALS = ('[mcp_servers.daecore.tools.recall_timeline]\napproval_mode = "approve"\n\n'
                    '[mcp_servers.daecore.tools.health]\napproval_mode = "approve"\n\n')
_CODEX_USER = ('\n[[hooks.PreToolUse]]\nmatcher = "Bash"\n[[hooks.PreToolUse.hooks]]\ntype = "command"\n'
               'command = "user-guard"\n\n[profiles.work]\nmodel = "gpt-6.1-sol"\n')
_USER_HOOK = {'matcher': 'Bash', 'hooks': [{'type': 'command', 'command': 'user-guard'}]}


@pytest.fixture(autouse=True)
def _setup_operation():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield


@pytest.fixture
def home(monkeypatch, tmp_path):
    root = tmp_path / 'home'
    root.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: root))
    monkeypatch.setenv('HOME', str(root))
    monkeypatch.setenv('USERPROFILE', str(root))
    monkeypatch.setenv('CODEX_HOME', str(root / '.codex'))
    monkeypatch.delenv('CLAUDE_CONFIG_DIR', raising=False)
    return root


def _params():
    return rendering.build_render_params(daecore_version='0.3.0')


def _plan(host: str):
    [plan] = [plan for plan in build_plan(enabled_hosts={host: True}, render_params=_params()) if plan.host == host]
    assert plan.planning_error is None, plan.planning_error
    return plan


def _item(host: str, target: Path):
    return [item for item in _plan(host).items if item.target_path == target]


def test_an_update_removes_the_retired_codex_hook_and_tool_approvals_and_keeps_the_users(home):
    template = rendering.render((template_root() / 'codex' / 'config.toml.patch').read_text(encoding='utf-8'),
                                _params())
    earlier = template + _CODEX_HOOK_BLOCK
    installed = TomlBlockEngine().plan(None, earlier, '0.2.0', template_hash=compute_content_hash(earlier)).payload
    anchor = '# _daecore_owned: codex.mcp_servers.daecore.tools.recall@1\n'
    config = home / '.codex' / 'config.toml'
    config.parent.mkdir()
    config.write_text(installed.replace(anchor, _CODEX_APPROVALS + anchor) + _CODEX_USER, encoding='utf-8')

    [item] = _item('codex', config)
    # Daecore's own earlier install, hook included, not an edit of the user's.
    assert item.merge_plan.action is MergeAction.STALE_REFRESH
    payload = item.merge_plan.payload
    document = tomllib.loads(payload)
    assert 'codex.hooks.authoring' not in payload and 'owned-attribution-hook' not in payload
    assert [group['matcher'] for group in document['hooks']['PreToolUse']] == ['Bash']
    assert set(document['mcp_servers']['daecore']['tools']) == {
        'recall', 'timeline', 'recent_context', 'inspect', 'remember', 'health'}
    assert document['profiles'] == {'work': {'model': 'gpt-6.1-sol'}}

    assert apply_plans([_plan('codex')]).failed == 0
    assert config.read_text(encoding='utf-8') == payload
    [again] = _item('codex', config)
    assert again.merge_plan.action is MergeAction.NOOP


def test_an_update_removes_the_retired_claude_hook_and_keeps_the_users(home):
    settings = home / '.claude' / 'settings.json'
    settings.parent.mkdir()
    user_settings = {'hooks': {'PreToolUse': [_USER_HOOK]}, 'theme': 'dark'}
    settings.write_text(JsonPatchEngine().plan(json.dumps(user_settings), _CLAUDE_HOOK_PATCH, '0.2.0',
                                               template_hash=compute_content_hash(_CLAUDE_HOOK_PATCH)).payload,
                        encoding='utf-8')

    [item] = _item('claude', settings)
    assert item.merge_plan.action is MergeAction.STALE_REFRESH
    assert apply_plans([_plan('claude')]).failed == 0
    # The hook and the setup stamps that recorded it both leave.
    assert json.loads(settings.read_text(encoding='utf-8')) == user_settings
    assert _item('claude', settings) == []


def test_a_settings_file_that_held_only_the_retired_hook_is_removed(home):
    settings = home / '.claude' / 'settings.json'
    settings.parent.mkdir()
    settings.write_text(JsonPatchEngine().plan(None, _CLAUDE_HOOK_PATCH, '0.2.0',
                                               template_hash=compute_content_hash(_CLAUDE_HOOK_PATCH)).payload,
                        encoding='utf-8')

    assert apply_plans([_plan('claude')]).failed == 0
    assert not settings.exists()


@pytest.mark.parametrize('content', [None, json.dumps({'hooks': {'PreToolUse': [_USER_HOOK]}}), '{not json'])
def test_nothing_is_planned_where_no_retired_entry_remains(home, content):
    settings = home / '.claude' / 'settings.json'
    if content is not None:
        settings.parent.mkdir()
        settings.write_text(content, encoding='utf-8')
    assert _item('claude', settings) == []
