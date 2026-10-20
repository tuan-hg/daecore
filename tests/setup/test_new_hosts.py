"""Released host formats and shared configuration survive setup and removal."""
import json

import pytest

from daecore.setup.hosts import host_integration, opencode_config_path
from daecore.setup.merge import jsonc
from daecore.setup.merge.json_patch import JsonPatchEngine
from daecore.setup.merge.types import MergeAction
from daecore.setup.plan import build_plan
from daecore.setup.render import RenderParams
from daecore.setup.uninstall import UninstallItem, resolve_uninstall_plan


@pytest.fixture
def params():
    return RenderParams('test', 17424, 'approve', 'C:/python/python.exe', '["C:/test/relay.py"]', 'C:/tool/daecore.exe')


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for name in ('HOME', 'USERPROFILE'):
        monkeypatch.setenv(name, str(tmp_path))
    for name in ('XDG_CONFIG_HOME', 'OPENCODE_CONFIG_DIR', 'OPENCODE_CONFIG'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'memory'))


def test_opencode_preserves_rules_and_jsonc_through_refresh_and_removal(tmp_path, params):
    root = tmp_path / '.config' / 'opencode'
    root.mkdir(parents=True)
    path = root / 'opencode.jsonc'
    original = '{ // preferences\n"model": "keep/model", "instructions": ["personal.md"], "mcp": {"other": {"type":"local","command":["other"]}},}\n'
    path.write_text(original)
    plans = build_plan(enabled_hosts={'opencode': True}, render_params=params)
    host = next(plan for plan in plans if plan.host == 'opencode')
    assert host.planning_error is None
    item = next(item for item in host.items if item.target_path == path)
    payload = item.merge_plan.payload
    assert '// preferences' in payload
    assert '"model": "keep/model"' in payload
    parsed = jsonc.loads(payload)
    assert parsed['instructions'] == ['personal.md', root.as_posix() + '/daecore-continuity.md']
    assert parsed['mcp']['other']['command'] == ['other']
    assert parsed['mcp']['daecore']['command'] == ['C:/python/python.exe', 'C:/test/relay.py']
    path.write_text(payload)
    again = build_plan(enabled_hosts={'opencode': True}, render_params=params)
    assert next(i for p in again if p.host == 'opencode' for i in p.items if i.target_path == path).merge_plan.action == MergeAction.NOOP
    removal = host_integration('opencode').artifacts[1].removal
    [removed] = resolve_uninstall_plan([UninstallItem(target_path=path, kind=removal.kind,
        sentinels=list(removal.sentinels), json_paths=list(removal.json_paths))])
    assert removed.planned_status == 'removed'
    remaining = removed.payload.decode()
    assert '// preferences' in remaining
    assert jsonc.loads(remaining) == jsonc.loads(original)
    # Creating a global AGENTS.md would suppress OpenCode's Claude fallback.
    assert not any(item.target_path.name == 'AGENTS.md' for item in host.items)


def test_opencode_removal_keeps_an_instruction_the_user_already_listed(tmp_path, params):
    root = tmp_path / '.config' / 'opencode'
    root.mkdir(parents=True)
    path = root / 'opencode.json'
    original = json.dumps({'instructions': [root.as_posix() + '/daecore-continuity.md', 'personal.md']})
    path.write_text(original)
    host = next(plan for plan in build_plan(enabled_hosts={'opencode': True}, render_params=params)
                if plan.host == 'opencode')
    payload = next(item for item in host.items if item.target_path == path).merge_plan.payload
    assert jsonc.loads(payload)['instructions'] == jsonc.loads(original)['instructions']
    path.write_text(payload)
    again = build_plan(enabled_hosts={'opencode': True}, render_params=params)
    assert next(i for p in again if p.host == 'opencode' for i in p.items if i.target_path == path).merge_plan.action == MergeAction.NOOP
    removal = host_integration('opencode').artifacts[1].removal
    [removed] = resolve_uninstall_plan([UninstallItem(target_path=path, kind=removal.kind,
        sentinels=list(removal.sentinels), json_paths=list(removal.json_paths))])
    assert jsonc.loads(removed.payload.decode())['instructions'] == jsonc.loads(original)['instructions']


def test_antigravity_rule_frontmatter_survives_rendering(params):
    host = next(p for p in build_plan(enabled_hosts={'antigravity': True}, render_params=params) if p.host == 'antigravity')
    assert host.planning_error is None
    rule = next(i.merge_plan.payload for i in host.items if i.target_path.name == 'daecore-continuity.md')
    assert rule.startswith('---\ntrigger: always_on\n')
    assert 'Continuity constitution' in rule
    assert 'daecore_setup_template:' in rule
    assert all('/.gemini/config/' in item.target_path.as_posix() for item in host.items)


def test_opencode_jsonc_precedence_preserves_other_config(tmp_path):
    root = tmp_path / '.config' / 'opencode'
    root.mkdir(parents=True)
    for name in ('opencode.json', 'opencode.jsonc'):
        (root / name).write_text('{}')
    assert opencode_config_path() == root / 'opencode.jsonc'


@pytest.mark.parametrize('lower,upper', [
    ('config.json', 'opencode.json'), ('config.json', 'opencode.jsonc'),
    ('opencode.json', 'opencode.jsonc'),
])
@pytest.mark.parametrize('content', [
    '{"instructions":["personal.md"]}',
    '{"mcp":{"daecore":{"type":"local","command":["personal"]}}}',
])
def test_opencode_refuses_multiple_user_layers_without_blocking_removal(tmp_path, params, lower, upper, content):
    from daecore.setup.uninstall import build_uninstall_plan

    root = tmp_path / '.config' / 'opencode'
    root.mkdir(parents=True)
    (root / lower).write_text(content)
    (root / upper).write_text('{"model":"keep/model"}')
    plans = build_plan(enabled_hosts={'opencode': True, 'codex': True}, render_params=params)
    host = next(plan for plan in plans if plan.host == 'opencode')
    assert host.planning_error and 'multiple user configuration files' in host.planning_error
    assert lower in host.planning_error and upper in host.planning_error
    assert not host.enabled
    assert next(plan for plan in plans if plan.host == 'codex').planning_error is None
    assert build_uninstall_plan()
    assert (root / lower).read_text() == content
    assert (root / upper).read_text() == '{"model":"keep/model"}'


@pytest.mark.parametrize('filename', ['config.json', 'opencode.json', 'opencode.jsonc'])
def test_opencode_accepts_one_user_configuration(tmp_path, params, filename):
    root = tmp_path / '.config' / 'opencode'
    root.mkdir(parents=True)
    (root / filename).write_text('{"instructions":["personal.md"]}')
    host = next(plan for plan in build_plan(enabled_hosts={'opencode': True}, render_params=params)
                if plan.host == 'opencode')
    assert host.planning_error is None
    config = next(item for item in host.items if item.target_path.name == filename)
    assert jsonc.loads(config.merge_plan.payload)['instructions'][0] == 'personal.md'


def test_opencode_custom_directory_does_not_use_ignored_legacy_config(tmp_path, monkeypatch, params):
    root = tmp_path / 'custom'
    root.mkdir()
    monkeypatch.setenv('OPENCODE_CONFIG_DIR', str(root))
    (root / 'config.json').write_text('{"instructions":["not-loaded.md"]}')
    assert opencode_config_path() == root / 'opencode.json'
    host = next(plan for plan in build_plan(enabled_hosts={'opencode': True}, render_params=params)
                if plan.host == 'opencode')
    assert host.planning_error is None
    assert (root / 'config.json').read_text() == '{"instructions":["not-loaded.md"]}'


def test_opencode_custom_directory_refuses_an_existing_global_layer(tmp_path, monkeypatch, params):
    root = tmp_path / '.config' / 'opencode'
    root.mkdir(parents=True)
    (root / 'opencode.json').write_text('{"instructions":["personal.md"]}')
    monkeypatch.setenv('OPENCODE_CONFIG_DIR', str(tmp_path / 'custom'))
    host = next(plan for plan in build_plan(enabled_hosts={'opencode': True}, render_params=params)
                if plan.host == 'opencode')
    assert host.planning_error and 'multiple user configuration files' in host.planning_error
    assert not (tmp_path / 'custom').exists()


def test_changed_instruction_reference_requires_review():
    template = json.dumps({'patches': [{'op': 'upsert-string', 'path': '/instructions',
        'sentinel': 'opencode.instructions.continuity@1', 'value': 'owned.md'}]})
    engine = JsonPatchEngine(comments=True)
    first = engine.plan('{"instructions":["user.md"]}', template, '1', template_hash='hash')
    changed = first.payload.replace('["user.md",', '["changed.md",')
    assert engine.plan(changed, template, '1', template_hash='hash').action == MergeAction.NOOP
    removed = jsonc.loads(first.payload)
    removed['instructions'].remove('owned.md')
    assert engine.plan(json.dumps(removed), template, '1', template_hash='hash').action == MergeAction.CUSTOMIZED


def test_opencode_existing_nested_server_is_never_shadowed(tmp_path, params):
    root = tmp_path / '.config' / 'opencode'
    root.mkdir(parents=True)
    original = '{"mcp":{"servers":{"daecore":{"type":"local","command":["personal"]}}}}'
    (root / 'opencode.json').write_text(original)
    host = next(p for p in build_plan(enabled_hosts={'opencode': True}, render_params=params) if p.host == 'opencode')
    config = next(i for i in host.items if i.target_path.suffix == '.json')
    assert config.merge_plan.action == MergeAction.ORPHAN_FILE_NO_MARKER
    assert '/mcp/servers/daecore' in config.merge_plan.rationale
    assert (root / 'opencode.json').read_text() == original


def test_uninstall_keeps_a_users_comment_when_settings_become_empty(tmp_path):
    template = json.dumps({'patches': [{'op': 'upsert-by-key', 'path': '/mcp/daecore',
        'sentinel': 'opencode.mcp.daecore@1', 'value': {'_daecore_owned': 'opencode.mcp.daecore@1', 'type': 'local'}}]})
    payload = JsonPatchEngine(comments=True).plan('{// Personal configuration\n}', template, '1', template_hash='hash').payload
    path = tmp_path / 'config.jsonc'
    path.write_text(payload)
    [removed] = resolve_uninstall_plan([UninstallItem(target_path=path, kind='jsonc-remove-by-key',
        sentinels=['opencode.mcp.daecore@1'], json_paths=['/mcp/daecore'])])
    assert not removed.unlink
    assert '// Personal configuration' in removed.payload.decode()


def test_instruction_reference_refresh_preserves_neighbor_comments():
    template = {'patches': [{'op': 'upsert-string', 'path': '/instructions',
        'sentinel': 'opencode.instructions.continuity@1', 'value': 'old-root/owned.md'}]}
    engine = JsonPatchEngine(comments=True)
    first = engine.plan('{"instructions":[/* personal rules */ "user.md"]}',
                        json.dumps(template), '1', template_hash='old')
    template['patches'][0]['value'] = 'new-root/owned.md'
    updated = engine.plan(first.payload, json.dumps(template), '2', template_hash='new')
    assert updated.action == MergeAction.STALE_REFRESH
    assert '/* personal rules */ "user.md"' in updated.payload
    assert jsonc.loads(updated.payload)['instructions'] == ['user.md', 'new-root/owned.md']
