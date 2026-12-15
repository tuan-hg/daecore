"""Production setup must follow the selected app, including across review and apply."""
import json
from pathlib import Path

import pytest

from daecore.daemon import runtime
from daecore.paths import home, relay_script_path
from daecore.setup import cli, render
from tests._helpers.relay_install import bundled_runtime
from tests._helpers.runtime_targets import make_runtime_target


@pytest.fixture
def managed(wired, runtime_replacement_authority, tmp_path, monkeypatch):
    for key in ('LOCALAPPDATA', 'XDG_DATA_HOME'):
        monkeypatch.setenv(key, str(tmp_path / 'private'))
    target = make_runtime_target(home())
    bundled_runtime(target, program=b'program', helper=b'launcher', notices=b'notices')
    assert relay_script_path().is_relative_to(tmp_path)
    runtime.publish_relay(target)
    runtime.flip_to(target)
    return target


def _plan():
    opts = cli.CliOptions(hosts=('codex', 'copilot'), plan_file=None, yes=True, refresh_templates=False,
                          check=False, interactive=False)
    return cli.resolve_setup_plan(opts, connected=True)


def test_selected_bundle_controls_real_setup_without_a_test_switch(managed, wired):
    params = render.build_render_params(daecore_version='test')
    assert (params.mcp_command, *json.loads(params.mcp_json_args)) == runtime.native_relay_command()
    plan = _plan()
    assert not isinstance(plan, int)
    assert plan.relay == runtime.selected_native_relay() and plan.relay.runtime == managed
    assert not wired.codex_config.exists()
    assert not relay_script_path().exists()
    assert cli.apply_setup_plan(plan) == 0
    assert '--managed' in wired.codex_config.read_text(encoding='utf-8')
    assert not relay_script_path().exists()
    assert '--managed' in wired.copilot_mcp.read_text(encoding='utf-8')
    assert (plan.relay.slot / 'mcp_relay.py').read_bytes() == b'launcher'


@pytest.mark.parametrize('change', ('program', 'helper', 'link', 'installed', 'switched'))
def test_damaged_or_changed_selection_cannot_write_an_approved_registration(managed, wired, change):
    plan = _plan()
    assert not isinstance(plan, int)
    binary = Path(runtime.native_relay_command()[0])
    if change == 'switched':
        new = make_runtime_target(home(), name='daecore-second')
        bundled_runtime(new, program=b'changed', helper=b'launcher', notices=b'notices')
        runtime.publish_relay(new)
        runtime.flip_to(new)
    elif change == 'link':
        binary.resolve().unlink()
    elif change == 'installed':
        (runtime.relay_source(managed).parent / '_relay' / binary.name).unlink()
    else:
        path = binary if change == 'program' else binary.with_name('mcp_relay.py')
        path.write_bytes(b'x' * path.stat().st_size)
    assert cli.apply_setup_plan(plan) == 1
    assert not wired.codex_config.exists() and not wired.copilot_mcp.exists()
    assert not relay_script_path().exists()
    if change != 'switched':
        with pytest.raises(render.RelayConfigurationError):
            render.build_render_params(daecore_version='test')
        assert _plan() == 1
        assert not wired.codex_config.exists()
