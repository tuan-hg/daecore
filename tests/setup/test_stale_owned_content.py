"""Daecore content the current template does not ship leaves with the next setup or update.

Every owned block in a managed file belongs to the row that manages it, so a
block an earlier template wrote is pruned whatever its namespace, and a Codex
approval table under Daecore's server outlives only the tools Daecore serves.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from daecore.sentinel.hashing import compute_content_hash
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from daecore.setup import render as rendering
from daecore.setup import template_root
from daecore.setup.execute import apply_plans
from daecore.setup.merge.toml_block import TomlBlockEngine
from daecore.setup.merge.types import MergeAction, SetupError
from daecore.setup.plan import build_plan

# Blocks an earlier template shipped: a hook outside Daecore's MCP server and
# an approval for a tool Daecore no longer serves.
_EARLIER_BLOCKS = (
    '\n# _daecore_owned: codex.hooks.authoring@1\n'
    '[[hooks.PreToolUse]]\nmatcher = "^mcp__daecore__(remember|update_citations)$"\n'
    '[[hooks.PreToolUse.hooks]]\ntype = "command"\ncommand = "owned-attribution-hook"\ntimeout = 5\n'
    '\n# _daecore_owned: codex.mcp_servers.daecore.tools.recall_lessons@1\n'
    '[mcp_servers.daecore.tools.recall_lessons]\napproval_mode = "approve"\n'
)
# Codex writes a per-tool approval table when a user approves a tool for good.
# Setup approves no correction tool, so the update_citations table stays the user's.
_CODEX_APPROVALS = ('[mcp_servers.daecore.tools.inspect_memory]\napproval_mode = "approve"\n\n'
                    '[mcp_servers.daecore.tools.update_citations]\napproval_mode = "approve"\n\n')
_CODEX_USER = ('\n[[hooks.PreToolUse]]\nmatcher = "Bash"\n[[hooks.PreToolUse.hooks]]\ntype = "command"\n'
               'command = "user-guard"\n\n[profiles.work]\nmodel = "gpt-6.1-sol"\n')
# User text that reads like setup structure when taken line by line.
_LOOKALIKE = (
    'Keep these lines verbatim:\n'
    '[mcp_servers.daecore.tools.recall_timeline]\n'
    'approval_mode = "approve"\n'
    '\n'
    '# _daecore_owned: codex.hooks.authoring@1\n'
    '# daecore-setup-template: v0.0.1 sha:00000000 content_hash:00000000\n'
)
_LOOKALIKE_ARRAY = (
    'notes = [\n'
    '  # _daecore_owned: codex.mcp_servers.daecore.tools.fake@1\n'
    '  "first",\n'
    '\n'
    '  "second",\n'
    ']\n'
)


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


def _codex_template() -> str:
    return rendering.render((template_root() / 'codex' / 'config.toml.patch').read_text(encoding='utf-8'), _params())


def _install(template: str, *, version: str = '0.2.0') -> str:
    return TomlBlockEngine().plan(None, template, version, template_hash=compute_content_hash(template)).payload


def _codex_item(config: Path):
    [plan] = [plan for plan in build_plan(enabled_hosts={'codex': True}, render_params=_params())
              if plan.host == 'codex']
    assert plan.planning_error is None, plan.planning_error
    [item] = [item for item in plan.items if item.target_path == config]
    return plan, item


def test_an_update_removes_what_an_earlier_template_shipped_and_keeps_the_users(home):
    installed = _install(_codex_template() + _EARLIER_BLOCKS)
    anchor = '# _daecore_owned: codex.mcp_servers.daecore.tools.recall@1\n'
    config = home / '.codex' / 'config.toml'
    config.parent.mkdir()
    config.write_text(installed.replace(anchor, _CODEX_APPROVALS + anchor) + _CODEX_USER, encoding='utf-8')

    plan, item = _codex_item(config)
    # Daecore's own earlier install, not an edit of the user's.
    assert item.merge_plan.action is MergeAction.STALE_REFRESH
    payload = item.merge_plan.payload
    document = tomllib.loads(payload)
    assert 'hooks.authoring' not in payload and 'owned-attribution-hook' not in payload
    assert [group['matcher'] for group in document['hooks']['PreToolUse']] == ['Bash']
    shipped = tomllib.loads(_codex_template())['mcp_servers']['daecore']['tools']
    assert set(document['mcp_servers']['daecore']['tools']) == {*shipped, 'update_citations'}
    assert document['profiles'] == {'work': {'model': 'gpt-6.1-sol'}}

    assert apply_plans([plan]).failed == 0
    assert config.read_text(encoding='utf-8') == payload
    assert _codex_item(config)[1].merge_plan.action is MergeAction.NOOP


def test_tool_approvals_are_pruned_only_against_the_served_tools():
    template = _codex_template()
    existing = _install(template) + '\n' + _CODEX_APPROVALS

    untouched = TomlBlockEngine().plan(existing, template, '0.2.0', template_hash=compute_content_hash(template))
    pruned = TomlBlockEngine(production_tools=PUBLIC_MCP_TOOL_NAMES).plan(
        existing, template, '0.2.0', template_hash=compute_content_hash(template))

    assert untouched.action is MergeAction.NOOP
    assert pruned.action is MergeAction.STALE_REFRESH
    tools = tomllib.loads(pruned.payload)['mcp_servers']['daecore']['tools']
    assert 'inspect_memory' not in tools and tools['update_citations'] == {'approval_mode': 'approve'}


def test_a_host_reordering_owned_blocks_is_not_an_edit():
    template = _codex_template()
    installed = _install(template)
    moved = ('# _daecore_owned: codex.mcp_servers.daecore.tools.inspect@1\n'
             '[mcp_servers.daecore.tools.inspect]\napproval_mode = "approve"\n')
    assert installed.count(moved) == 1
    # Codex groups tables when it rewrites its config; the block lands last.
    reordered = installed.replace(moved, '') + '\n[profiles.work]\nmodel = "m"\n\n' + moved
    engine = TomlBlockEngine(production_tools=PUBLIC_MCP_TOOL_NAMES)

    same = engine.plan(reordered, template, '0.2.0', template_hash=compute_content_hash(template))
    dropped = '# _daecore_owned: codex.mcp_servers.daecore.tools.recent_context@1\n'
    later = template.replace(dropped + '[mcp_servers.daecore.tools.recent_context]\napproval_mode = "approve"\n\n', '')
    assert later != template
    smaller = engine.plan(reordered, later, '0.3.0', template_hash=compute_content_hash(later))

    assert same.action is MergeAction.NOOP
    assert smaller.action is MergeAction.STALE_REFRESH
    assert 'recent_context' not in smaller.payload
    edited = reordered.replace('tool_timeout_sec = 60', 'tool_timeout_sec = 99')
    assert edited != reordered
    restored = engine.plan(edited, later, '0.3.0', template_hash=compute_content_hash(later))
    assert restored.action is MergeAction.STALE_REFRESH and 'edited' in restored.rationale


@pytest.mark.parametrize('quote', ["'''", '"""'])
def test_text_inside_values_is_never_read_as_structure(quote):
    template = _codex_template()
    user = f'[profiles.work]\ndeveloper_instructions = {quote}\n{_LOOKALIKE}{quote}\n{_LOOKALIKE_ARRAY}'
    expected = tomllib.loads(user)['profiles']
    engine = TomlBlockEngine(production_tools=PUBLIC_MCP_TOOL_NAMES)
    template_hash = compute_content_hash(template)

    merged = engine.plan(user, template, '0.3.0', template_hash=template_hash)
    assert merged.action is MergeAction.MERGE_KEYS
    assert user in merged.payload
    assert tomllib.loads(merged.payload)['profiles'] == expected
    assert engine.plan(merged.payload, template, '0.3.0', template_hash=template_hash).action is MergeAction.NOOP

    upgraded = engine.plan(_install(template + _EARLIER_BLOCKS) + '\n' + user, template, '0.3.0',
                           template_hash=template_hash)
    assert upgraded.action is MergeAction.STALE_REFRESH
    assert user in upgraded.payload and 'owned-attribution-hook' not in upgraded.payload

    removed, changed = engine.remove(merged.payload, ['codex.mcp_servers.daecore@1'])
    assert changed and user in removed
    assert tomllib.loads(removed) == {'profiles': expected}


def _engine():
    return TomlBlockEngine(production_tools=PUBLIC_MCP_TOOL_NAMES)


def test_a_quoted_bracket_in_a_table_name_bounds_the_pruned_table():
    template = _codex_template()
    user = '[projects."a]b"]\ntrust_level = "trusted"\n'
    existing = _install(template) + '\n[mcp_servers.daecore.tools.inspect_memory]\napproval_mode = "approve"\n' + user

    plan = _engine().plan(existing, template, '0.3.0', template_hash=compute_content_hash(template))

    document = tomllib.loads(plan.payload)
    assert document['projects'] == {'a]b': {'trust_level': 'trusted'}}
    assert 'inspect_memory' not in document['mcp_servers']['daecore']['tools']


@pytest.mark.parametrize('separator', [0x85, 0x2028, 0x2029])
def test_line_separators_inside_a_string_stay_string_content(separator):
    template = _codex_template()
    template_hash = compute_content_hash(template)
    text = chr(separator).join(['keep', '# _daecore_owned: codex.hooks.authoring@1',
                                '[mcp_servers.daecore.tools.recall_timeline]'])
    user = f'[profiles.work]\nnote = "{text}"\n'
    engine = _engine()

    merged = engine.plan(user, template, '0.3.0', template_hash=template_hash)
    assert user in merged.payload and tomllib.loads(merged.payload)['profiles']['work']['note'] == text
    assert engine.plan(merged.payload, template, '0.3.0', template_hash=template_hash).action is MergeAction.NOOP

    removed, _ = engine.remove(merged.payload, ['codex.mcp_servers.daecore@1'])
    assert tomllib.loads(removed) == {'profiles': {'work': {'note': text}}}


@pytest.mark.parametrize('header', ['[mcp_servers."daecore".tools.update_citations]',
                                    '[mcp_servers . daecore . tools . update_citations]'])
def test_uninstall_reaches_server_tables_however_their_keys_are_spelled(header):
    installed = _install(_codex_template()) + f'\n{header}\napproval_mode = "approve"\n\n[profiles.work]\nmodel = "m"\n'

    removed, changed = TomlBlockEngine().remove(installed, ['codex.mcp_servers.daecore@1'])

    assert changed and tomllib.loads(removed) == {'profiles': {'work': {'model': 'm'}}}


def test_uninstall_keeps_a_healthy_server_beside_a_stranded_one():
    installed = ('[mcp_servers.custom]\ncommand = "custom-server"\n\n'
                 '# _daecore_owned: codex.mcp_servers.custom.env@1\n[mcp_servers.custom.env]\nLEVEL = "1"\n\n'
                 + _install(_codex_template()) + '\n[mcp_servers.daecore.tools.update_citations]\napproval_mode = "approve"\n')

    removed, changed = TomlBlockEngine().remove(installed, ['codex.mcp_servers.daecore@1'])

    assert changed and tomllib.loads(removed) == {'mcp_servers': {'custom': {'command': 'custom-server'}}}


def test_uninstall_refuses_what_it_cannot_leave_launchable():
    # Dotted keys define the server outside any table header of its own.
    stranded = '[mcp_servers]\ndaecore.tools.health.approval_mode = "approve"\n'

    with pytest.raises(SetupError, match='without a transport'):
        TomlBlockEngine().remove(stranded, ['codex.mcp_servers.daecore@1'])


def test_a_served_approval_right_after_an_owned_table_stays_the_hosts():
    template = _codex_template()
    approval = '[mcp_servers.daecore.tools.update_citations]\napproval_mode = "approve"\n'
    installed = _install(template)
    assert installed.count('tool_timeout_sec = 60\n') == 1
    existing = installed.replace('tool_timeout_sec = 60\n', 'tool_timeout_sec = 60\n' + approval)
    later = template.replace('startup_timeout_sec = 60', 'startup_timeout_sec = 90')
    engine = _engine()

    same = engine.plan(existing, template, '0.2.0', template_hash=compute_content_hash(template))
    newer = engine.plan(existing, later, '0.3.0', template_hash=compute_content_hash(later))

    assert same.action is MergeAction.NOOP
    assert newer.action is MergeAction.STALE_REFRESH
    tools = tomllib.loads(newer.payload)['mcp_servers']['daecore']['tools']
    assert tools['update_citations'] == {'approval_mode': 'approve'}


def test_a_host_approval_for_a_tool_setup_now_approves_becomes_setups_block():
    template = _codex_template()
    block = ('# _daecore_owned: codex.mcp_servers.daecore.tools.health@1\n'
             '[mcp_servers.daecore.tools.health]\napproval_mode = "approve"\n\n')
    earlier = template.replace(block, '')
    assert earlier != template
    existing = _install(earlier) + '\n[mcp_servers.daecore.tools.health]\napproval_mode = "approve"\n'

    plan = _engine().plan(existing, template, '0.3.0', template_hash=compute_content_hash(template))

    assert plan.action is MergeAction.STALE_REFRESH
    assert plan.payload.count('[mcp_servers.daecore.tools.health]') == 1
    assert block.rstrip('\n') in plan.payload
    assert tomllib.loads(plan.payload)['mcp_servers']['daecore']['tools']['health'] == {'approval_mode': 'approve'}


def test_a_renamed_server_leaves_no_table_without_a_transport():
    template = _codex_template()
    existing = _install(template) + '\n[mcp_servers.daecore.tools.update_citations]\napproval_mode = "approve"\n'
    renamed = template.replace('mcp_servers.daecore', 'mcp_servers.daecore_next')
    assert renamed != template

    plan = _engine().plan(existing, renamed, '0.3.0', template_hash=compute_content_hash(renamed))

    assert plan.action is MergeAction.STALE_REFRESH
    servers = tomllib.loads(plan.payload)['mcp_servers']
    assert set(servers) == {'daecore_next'} and servers['daecore_next']['command']


@pytest.mark.parametrize('marker', ['codex.hooks.authoring', 'codex.hooks.authoring@1@2', 'codex.hooks.authoring@'],
                         ids=['no-version', 'double-at', 'empty-version'])
@pytest.mark.parametrize('separator', ['\n', ''], ids=['after-a-blank', 'right-after-owned-keys'])
def test_a_malformed_ownership_comment_owns_nothing(marker, separator):
    template = _codex_template()
    user = f'# _daecore_owned: {marker}\n[profiles.work]\nmodel = "m"\n'
    existing = _install(template) + separator + user
    later = template.replace('startup_timeout_sec = 60', 'startup_timeout_sec = 90')
    assert later != template
    engine = _engine()

    same = engine.plan(existing, template, '0.2.0', template_hash=compute_content_hash(template))
    newer = engine.plan(existing, later, '0.3.0', template_hash=compute_content_hash(later))
    removed, changed = engine.remove(existing, ['codex.mcp_servers.daecore@1'])

    assert same.action is MergeAction.NOOP
    assert newer.action is MergeAction.STALE_REFRESH and user in newer.payload
    assert changed and user in removed
    assert tomllib.loads(removed) == {'profiles': {'work': {'model': 'm'}}}


def test_a_template_table_without_an_ownership_comment_is_refused():
    template = ('# _daecore_owned: codex.mcp_servers.daecore@1\n[mcp_servers.daecore]\ncommand = "x"\n'
                '[mcp_servers.daecore.env]\nLEVEL = "1"\n')

    with pytest.raises(SetupError, match='mcp_servers.daecore.env'):
        TomlBlockEngine().plan(None, template, '0.3.0', template_hash=compute_content_hash(template))
