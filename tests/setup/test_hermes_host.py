"""Hermes Agent's own files survive setup, a Hermes rewrite and removal."""
import io
import os

import pytest
import yaml
from ruamel.yaml import YAML

from daecore import __version__
from daecore.setup.assurance_provider import inspect_host_integrations, owned_hosts
from daecore.setup.detection import detect_all
from daecore.setup.hosts import hermes_home, host_integration
from daecore.setup.merge.types import MergeAction
from daecore.setup.plan import build_plan
from daecore.setup.render import RenderParams, build_render_params
from daecore.setup.uninstall import UninstallItem, resolve_uninstall_plan

# The shapes Hermes's installer seeds: whitespace-only lines, explicit nulls
# and a commented-out example of the server table.
CONFIG = (
    '# Hermes configuration\n'
    'model:\n'
    '  default: "example/model"\n'
    '  \n'
    '  context_length: null\n'
    '\n'
    '# mcp_servers:\n'
    '#   time:\n'
    '#     command: uvx\n'
)
SOUL = '# Persona\n\nYou are a careful assistant.\n'


@pytest.fixture
def params(tmp_path):
    return RenderParams('test', 17424, 'approve', 'C:/python/pythonw.exe', '["C:/test/relay.py"]',
                        'C:/tool/daecore.exe', daecore_home=str(tmp_path / 'memory'))


@pytest.fixture
def home(tmp_path, monkeypatch):
    for name in ('HOME', 'USERPROFILE'):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'memory'))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'hermes-home'))
    return tmp_path / 'hermes-home'


def _started(home, *, config=CONFIG, soul=SOUL):
    home.mkdir(parents=True)
    (home / 'config.yaml').write_text(config, encoding='utf-8', newline='')
    if soul is not None:
        (home / 'SOUL.md').write_text(soul, encoding='utf-8', newline='')
    return home


def _plan(params):
    return next(plan for plan in build_plan(enabled_hosts={'hermes': True}, render_params=params)
                if plan.host == 'hermes')


def _install(params):
    """Write every planned payload, as apply does, and return the plan."""
    host = _plan(params)
    for item in host.items:
        if item.merge_plan.is_writable:
            item.target_path.parent.mkdir(parents=True, exist_ok=True)
            item.target_path.write_text(item.merge_plan.payload, encoding='utf-8', newline='')
    return host


def _removed(path):
    row = next(artifact for artifact in host_integration('hermes').artifacts if artifact.relpath == path.name)
    [resolved] = resolve_uninstall_plan([UninstallItem(
        target_path=path, kind=row.removal.kind, sentinels=list(row.removal.sentinels),
        json_paths=list(row.removal.json_paths), md_section=row.removal.md_section)])
    return resolved


@pytest.mark.skipif(os.name != 'nt', reason='Windows data home')
def test_hermes_home_follows_local_app_data_on_windows(tmp_path, monkeypatch):
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
    assert hermes_home() == tmp_path / 'local' / 'hermes'
    monkeypatch.delenv('LOCALAPPDATA')
    assert hermes_home() == tmp_path / 'AppData' / 'Local' / 'hermes'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX data home')
def test_hermes_home_is_a_dot_folder_on_posix(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    assert hermes_home() == tmp_path / '.hermes'


def test_hermes_home_override_names_the_managed_home(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', '~/profiles/work')
    assert hermes_home() == tmp_path / 'profiles' / 'work'


def test_detection_needs_the_file_hermes_writes_not_the_folder(home):
    (home / 'skills' / 'daecore-management').mkdir(parents=True)
    signal = detect_all()['hermes']
    assert not signal.detected and 'start Hermes once' in signal.note
    (home / 'config.yaml').write_text(CONFIG)
    assert detect_all()['hermes'].detected


def test_setup_waits_for_the_files_hermes_creates_and_creates_nothing(home, params):
    host = _plan(params)
    assert host.planning_error is None and host.enabled
    assert {item.target_path.name: item.merge_plan.action for item in host.items} == {
        'SOUL.md': MergeAction.AWAITS_HOST_FILE, 'config.yaml': MergeAction.AWAITS_HOST_FILE,
    }
    assert all('start Hermes Agent once' in item.merge_plan.rationale for item in host.items)
    assert not any(item.merge_plan.is_writable for item in host.items)
    assert not home.exists()
    assert 'hermes' not in owned_hosts([host])


def test_setup_keeps_every_byte_hermes_and_the_user_wrote(home, params):
    _started(home)
    host = _install(params)
    assert host.planning_error is None
    assert {item.target_path.relative_to(home).as_posix() for item in host.items} == {
        'SOUL.md', 'config.yaml', 'skills/daecore-management/SKILL.md',
        'skills/daecore-management/references/connect-any-host.md',
        'skills/daecore-management/references/maintain.md',
        'skills/daecore-management/references/diagnose.md',
    }
    config = (home / 'config.yaml').read_text(encoding='utf-8')
    assert config.startswith(CONFIG)
    soul = (home / 'SOUL.md').read_text(encoding='utf-8')
    assert soul.startswith(SOUL) and 'Continuity constitution' in soul
    assert all(item.merge_plan.action is MergeAction.NOOP for item in _plan(params).items)
    assert 'hermes' in owned_hosts([_plan(params)])


def test_the_entry_names_the_relay_and_the_home_hermes_would_not_pass_on(home, params, tmp_path):
    _started(home)
    _install(params)
    read = yaml.safe_load((home / 'config.yaml').read_text(encoding='utf-8'))
    entry = read['mcp_servers']['daecore']
    assert entry['command'] == 'C:/python/pythonw.exe' and entry['args'] == ['C:/test/relay.py']
    # Hermes starts a server with a filtered environment, so the entry carries the home itself.
    assert entry['env'] == {
        'DAECORE_CLI': 'C:/tool/daecore.exe', 'DAECORE_DAEMON_PORT': '17424',
        'DAECORE_HOME': (tmp_path / 'memory').as_posix(), 'DAECORE_SPAWN_TIMEOUT': '60',
    }
    # Hermes reads each top-level scalar as a setting; setup adds none.
    assert {key for key in read if key != 'model'} == {'mcp_servers', '_daecore_setup'}
    assert isinstance(read['_daecore_setup'], dict)


def test_removal_returns_the_configuration_byte_for_byte_and_the_persona_text(home, params):
    _started(home)
    _install(params)
    config, soul = _removed(home / 'config.yaml'), _removed(home / 'SOUL.md')
    assert config.planned_status == soul.planned_status == 'removed'
    assert not config.unlink and not soul.unlink
    assert config.payload.decode('utf-8') == CONFIG
    # The section engine leaves the blank line it separated the section with.
    assert soul.payload.decode('utf-8') == SOUL + '\n'


def test_removal_leaves_an_emptied_persona_file_for_hermes_to_find(home, params):
    # Hermes writes its default persona into a missing SOUL.md; an empty one is the user's choice.
    _started(home, soul='')
    _install(params)
    resolved = _removed(home / 'SOUL.md')
    assert resolved.planned_status == 'removed' and not resolved.unlink
    assert resolved.payload.strip() == b''


def test_the_entry_survives_hermes_rewriting_its_configuration(home, params):
    _started(home, config=CONFIG + 'mcp_servers:\n  time:\n    command: uvx\n')
    _install(params)
    path = home / 'config.yaml'
    # Hermes saves through a comment-keeping round trip that respells nulls and blank lines.
    editor = YAML(typ='rt')
    editor.preserve_quotes = True
    editor.width = 2 ** 31 - 1
    editor.indent(mapping=2, sequence=4, offset=2)
    document = editor.load(path.read_text(encoding='utf-8'))
    document['model']['default'] = 'other/model'
    rewritten = io.StringIO()
    editor.dump(document, rewritten)
    assert rewritten.getvalue() != path.read_text(encoding='utf-8')
    path.write_text(rewritten.getvalue(), encoding='utf-8', newline='')
    config = next(item for item in _plan(params).items if item.target_path == path)
    assert config.merge_plan.action is MergeAction.NOOP
    assert yaml.safe_load(_removed(path).payload) == {
        'model': {'default': 'other/model', 'context_length': None}, 'mcp_servers': {'time': {'command': 'uvx'}},
    }


def test_a_server_the_user_named_daecore_is_never_replaced(home, params):
    original = 'mcp_servers:\n  daecore:\n    command: personal\n'
    _started(home, config=original)
    config = next(item for item in _plan(params).items if item.target_path.name == 'config.yaml')
    assert config.merge_plan.action is MergeAction.ORPHAN_FILE_NO_MARKER
    assert (home / 'config.yaml').read_text(encoding='utf-8') == original


def test_removal_takes_out_only_a_server_table_setup_added(home, params):
    _started(home)
    _install(params)
    assert yaml.safe_load((home / 'config.yaml').read_text(encoding='utf-8'))['_daecore_setup']['tables'] == ['mcp_servers']
    assert _removed(home / 'config.yaml').payload.decode('utf-8') == CONFIG


def test_removal_keeps_an_empty_server_table_the_user_wrote(home, params):
    original = 'model: x\nmcp_servers: {}\n'
    _started(home, config=original)
    _install(params)
    assert 'tables' not in yaml.safe_load((home / 'config.yaml').read_text(encoding='utf-8'))['_daecore_setup']
    assert _removed(home / 'config.yaml').payload.decode('utf-8') == original


@pytest.mark.parametrize('config', [
    'model: x\n_daecore_setup: mine\n',
    'model: x\n_daecore_setup:\n  note: mine\n',
    'model: x\n_daecore_setup_version: mine\n',
])
def test_a_key_of_the_users_under_setups_own_name_is_never_read_as_setups(home, params, config):
    _started(home, config=config)
    plans = build_plan(enabled_hosts={'hermes': True, 'codex': True}, render_params=params)
    assert 'setup did not write' in next(plan for plan in plans if plan.host == 'hermes').planning_error
    assert next(plan for plan in plans if plan.host == 'codex').planning_error is None
    assert (home / 'config.yaml').read_text(encoding='utf-8') == config


def test_a_configuration_setup_cannot_place_into_stops_only_hermes(home, params):
    _started(home, config='{model: x}\n')
    plans = build_plan(enabled_hosts={'hermes': True, 'codex': True}, render_params=params)
    hermes = next(plan for plan in plans if plan.host == 'hermes')
    assert 'without reformatting' in hermes.planning_error and '--guide' in hermes.planning_error
    assert next(plan for plan in plans if plan.host == 'codex').planning_error is None
    assert (home / 'config.yaml').read_text(encoding='utf-8') == '{model: x}\n'


def test_a_persona_file_deleted_later_is_drift_not_a_failure(home, relay_renderer, monkeypatch):
    monkeypatch.setattr('daecore.setup.render.find_executable', lambda name: f'C:/bin/{name}.exe')
    _started(home)
    _install(build_render_params(daecore_version=__version__))
    current = inspect_host_integrations().drifted_targets
    (home / 'SOUL.md').unlink()
    host = _plan(build_render_params(daecore_version=__version__))
    assert host.planning_error is None
    assert next(item for item in host.items if item.target_path.name == 'SOUL.md'
                ).merge_plan.action is MergeAction.AWAITS_HOST_FILE
    assert 'hermes' in owned_hosts([host])
    inspection = inspect_host_integrations()
    assert (inspection.planning_failures, inspection.drifted_targets) == (0, current + 1)
