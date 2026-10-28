"""Persistent installers must survive handoff without trusting directory names."""
import json
import sys

import pytest

import _daecore_entry
from daecore.daemon import runtime


def uv_receipt(root, *, name='daecore', command='daecore'):
    (root / 'uv-receipt.toml').write_text(
        '[tool]\nrequirements = [{ name = ' + json.dumps(name) + ' }]\n'
        'entrypoints = [{ name = ' + json.dumps(command) + ', install-path = '
        + json.dumps(str(root / 'bin' / command)) + ' }]\n', encoding='utf-8',
    )


def test_uv_receipt_carries_seed_through_the_runtime_boundary(tmp_path, monkeypatch):
    uv_receipt(tmp_path)
    monkeypatch.setattr(sys, 'executable', str(tmp_path / 'Scripts' / 'python.exe'))
    assert runtime.recorded_seed_venv({}) == tmp_path
    assert _daecore_entry.seed_manager(tmp_path) == 'uv'


@pytest.mark.parametrize('fault', ['package', 'command', 'relative', 'malformed', 'ambiguous', 'dependency-only', 'foreign-entrypoint'])
def test_unproven_uv_environment_is_not_a_seed(tmp_path, fault):
    uv_receipt(tmp_path, name='other' if fault == 'package' else 'daecore',
               command='other' if fault == 'command' else 'daecore')
    receipt = tmp_path / 'uv-receipt.toml'
    if fault == 'relative':
        receipt.write_text('[tool]\nrequirements=[{name="daecore"}]\n'
                           'entrypoints=[{name="daecore",install-path="relative.exe"}]\n')
    elif fault == 'malformed':
        receipt.write_text('[tool]\nrequirements="daecore"\nentrypoints=[]\n')
    elif fault == 'ambiguous':
        (tmp_path / 'pipx_metadata.json').write_text('{"main_package":{"apps":["daecore"]}}')
    elif fault == 'dependency-only':
        receipt.write_text(receipt.read_text().replace('requirements = [', 'requirements = [{name="other"},'))
    elif fault == 'foreign-entrypoint':
        receipt.write_text(receipt.read_text().replace('install-path =', 'from="other", install-path ='))
    assert _daecore_entry.seed_manager(tmp_path) is None


def test_path_name_alone_cannot_claim_installer_ownership(tmp_path):
    root = tmp_path / 'pipx' / 'venvs' / 'daecore'
    root.mkdir(parents=True)
    assert _daecore_entry.seed_manager(root) is None


def test_uv_launchers_resolve_without_default_directory_layout(tmp_path):
    uv_receipt(tmp_path)
    scripts = tmp_path / ('Scripts' if sys.platform == 'win32' else 'bin')
    scripts.mkdir()
    script = scripts / ('daecore.exe' if sys.platform == 'win32' else 'daecore')
    script.write_text(f'#!{scripts / "python.exe"}\nfrom _daecore_entry import main\n')
    shim = tmp_path / 'separate-command'
    shim.write_bytes(script.read_bytes())
    assert runtime.seed_launcher_from_path(shim) == script
    shim.write_text(f'#!{tmp_path / "foreign/Scripts/python.exe"}\nfrom _daecore_entry import main\n')
    assert runtime.seed_launcher_from_path(shim) is None


def test_explicit_new_launcher_warns_about_the_old_path_entry(tmp_path, monkeypatch):
    from daecore.relay_support import spawn_broker

    seed = tmp_path / 'uv'
    seed.mkdir()
    uv_receipt(seed)
    monkeypatch.setattr(sys, 'executable', str(seed / 'Scripts' / 'python.exe'))
    monkeypatch.setattr(spawn_broker, 'find_executable', lambda _name: str(tmp_path / 'old-pipx.exe'))
    hint = runtime.launcher_conflict_hint()
    assert 'old-pipx.exe' in hint and 'Keep the Daecore home' in hint
    assert runtime.uninstall_hint().startswith('Run `uv tool uninstall daecore`')
