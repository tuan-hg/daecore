"""What Doctor says of a workspace deleted by hand, and that the command it gives clears the finding."""
from __future__ import annotations

import pytest

from daecore.assurance_runtime.builtin import build_builtin_catalog
from daecore.config import load_config
from daecore.doctor.findings import FINDINGS
from daecore.paths import home
from daecore.retrieval.assurance_provider.index_check import RetrievalProvider
from daecore.security.key_material import bootstrap_master
from tests.workspace.test_leftover_workspaces import PHOTOS, remove
from tests.workspace.test_leftover_workspaces import installation as _installation_fixture

installation = _installation_fixture
pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'model_free_release')


def test_the_index_check_gives_the_command_that_clears_it(installation, capsys, monkeypatch):
    from daecore.workspace import project_membership

    def looks():
        config = load_config()
        check = RetrievalProvider(config, bootstrap_master(config=config).key, workspace_count=1)
        health = build_builtin_catalog().health_contracts['index.retrieval.health']
        full = check.observe_campaign(health, None)
        with monkeypatch.context() as service:
            # The service looks every few minutes, so its look must not open the memory store for a name.
            service.setattr(project_membership, 'read_projects', lambda *_args, **_kwargs: pytest.fail('store opened'))
            quick = check.observe(health)
        return [(result.verdict.value, result.reason_code, result.details) for result in (quick, full)]

    clean = [('pass', 'retrieval_generation_verified', ())] * 2
    assert looks() == clean
    installation.delete_by_hand(PHOTOS)
    assert looks() == [('warn', 'workspace_leftovers', (f'daecore remove {PHOTOS}',)),
                       ('warn', 'workspace_leftovers', ('daecore remove photos',))]
    assert '`daecore remove`' in FINDINGS['workspace_leftovers'].fix
    assert remove('photos', capsys)[0] == 0
    assert looks() == clean


def test_doctor_shows_the_command_when_the_settings_no_longer_load(installation, capsys):
    """Only the list was edited, so no command can load the settings and Doctor's index check cannot run."""
    from daecore.doctor.session import run_doctor

    def settings_check():
        result = run_doctor(home_dir=home())
        return next(check for area in result.areas for check in area.checks if check.check_id == 'runtime.settings.health')

    assert settings_check().reason_code == 'settings_file_verified'
    installation.delete_by_hand(PHOTOS, settings=False)
    check = settings_check()
    assert (check.verdict.value, check.reason_code) == ('failed', 'configuration_workspaces_differ')
    assert f'`daecore remove {PHOTOS}`' in check.details[0] and FINDINGS[check.reason_code].fix
    assert remove(PHOTOS, capsys)[0] == 0
    assert settings_check().reason_code == 'settings_file_verified'
