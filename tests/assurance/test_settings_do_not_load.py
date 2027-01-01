"""What Doctor says when the settings do not load: one check gives the cause and the repair, the others point to it."""
from __future__ import annotations

import os
import re
from contextlib import contextmanager

import pytest

from daecore.assurance_runtime.builtin import build_builtin_catalog
from daecore.config import load_config
from daecore.daemon.assurance_provider.settings_file import SettingsFileProvider
from daecore.doctor.findings import FINDINGS
from daecore.paths import home
from daecore.workspace.registry import load_registry, registry_path
from tests._helpers.workspace_registry import damage_beyond_repair
from tests.workspace.test_leftover_workspaces import AGAIN, NOTES, PHOTOS, remove
from tests.workspace.test_leftover_workspaces import installation as _installation_fixture

installation = _installation_fixture
pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'model_free_release')
NEED_THE_SETTINGS = {
    'models.inference.health', 'index.retrieval.health', 'index.workspace_files.health',
    'index.workspace_folders.health', 'memory.code-references.health',
}


# Each makes the list unusable. Leaving it does what the message then says.

@contextmanager
def _damaged():
    whole = registry_path().read_bytes()
    damage_beyond_repair()
    yield
    registry_path().write_bytes(whole)


@contextmanager
def _written_by_another_version():
    registry_path().write_bytes(registry_path().read_bytes().replace(b'registry_version = 3', b'registry_version = 4'))
    yield
    registry_path().unlink()  # No folder has to be added again while the last good copy is there.


@contextmanager
def _open_in_another_program():
    if os.name == 'nt':
        import win32con
        import win32file

        handle = win32file.CreateFile(
            str(registry_path()), win32con.GENERIC_READ, 0, None, win32con.OPEN_EXISTING, 0, None)
        yield
        handle.Close()
    else:
        mode = registry_path().stat().st_mode
        registry_path().chmod(0)
        yield
        registry_path().chmod(mode)


UNUSABLE_LIST = {
    'damaged': (_damaged, 'workspaces.toml is damaged: it is not valid TOML at line 1, column 20; correct that place '),
    'another version': (_written_by_another_version, 'workspaces.toml has registry_version=4; this Daecore expects 3; '
                                                     'run the Daecore version that wrote it, or delete the file '),
    'cannot be opened': (_open_in_another_program, 'workspaces.toml cannot be read: '),
}


def _checks() -> dict:
    from daecore.doctor.session import run_doctor

    return {check.check_id: check for area in run_doctor(home_dir=home()).areas for check in area.checks}


@pytest.mark.parametrize(('trouble', 'detail'), UNUSABLE_LIST.values(), ids=UNUSABLE_LIST)
def test_doctor_names_an_unusable_workspace_list_once_and_its_advice_clears_it(installation, trouble, detail):
    before = load_registry()
    with trouble():
        checks = _checks()

    settings = checks.pop('runtime.settings.health')
    assert (settings.name, settings.verdict.value, settings.reason_code) == (
        'Settings file', 'failed', 'workspace_registry_unavailable')
    assert settings.details[0].startswith(detail) and home().name not in settings.details[0]
    assert {key for key, check in checks.items() if check.reason_code == 'configuration_not_loaded'} == NEED_THE_SETTINGS
    assert f'{settings.name} check' in FINDINGS['configuration_not_loaded'].fix

    checks = _checks()
    assert checks['runtime.settings.health'].reason_code == 'settings_file_verified'
    assert 'configuration_not_loaded' not in {check.reason_code for check in checks.values()}
    assert load_registry() == before


def test_deleting_a_damaged_list_and_adding_the_folders_again_clears_it_too(installation, capsys):
    """The second repair the message offers. Doctor then gives each command that is still needed."""
    damage_beyond_repair()
    registry_path().unlink()

    settings = _checks()['runtime.settings.health']
    left = re.findall(r'`daecore remove (ws-[a-z]+)`', settings.details[0])
    assert settings.reason_code == 'configuration_workspaces_differ' and set(left) == {NOTES, PHOTOS}
    for workspace in left:
        assert remove(workspace, capsys)[0] == 0
    installation.register(AGAIN, 'photos', installation.root / 'photos')

    assert _checks()['runtime.settings.health'].reason_code == 'settings_file_verified'


@contextmanager
def _settings_gone():
    for name in ('daecore.toml', 'daecore.toml.last-valid'):
        (home() / name).unlink(missing_ok=True)
    yield


def _settings_hold(line: str):
    @contextmanager
    def trouble():
        (home() / 'daecore.toml.last-valid').unlink(missing_ok=True)
        with (home() / 'daecore.toml').open('a', encoding='utf-8') as stream:
            stream.write(f'\n{line}\n')
        yield
    return trouble


@pytest.mark.parametrize(('trouble', 'reason'), [
    (_settings_gone, 'configuration_authority_missing'),
    (_settings_hold('this is [not toml'), 'configuration_authority_invalid'),
    (_settings_hold('[search]\nresults = -1'), 'configuration_authority_invalid'),
    (_settings_hold(f'[workspace."{PHOTOS}".discovery]\nenabled = "sometimes"'), 'configuration_authority_invalid'),
    (_settings_hold('[workspace."ws-nobodyadded"]'), 'configuration_workspaces_differ'),
    *((trouble, 'workspace_registry_unavailable') for trouble, _detail in UNUSABLE_LIST.values()),
])
def test_whenever_the_settings_do_not_load_the_settings_check_says_why(installation, trouble, reason):
    """Otherwise the checks that point there would point at nothing."""
    check = SettingsFileProvider(home())
    health = build_builtin_catalog().health_contracts['runtime.settings.health']
    load_config()
    assert check.observe(health).verdict.value == 'pass'

    with trouble():
        with pytest.raises(ValueError):
            load_config()
        result = check.observe(health)

    assert (result.verdict.value, result.reason_code) == ('fail', reason)
    assert FINDINGS[reason].fix
