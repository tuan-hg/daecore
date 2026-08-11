"""Status project scope comes only from the workspace registry."""
from unittest import mock

from daecore.cli import exit_codes
from tests.cli.test_status_doctor_json_contract import _run_json, _status_args, dc


def test_status_from_home_dir_reports_no_phantom_project_scope(
    tmp_path, monkeypatch,
):
    """From the user's home directory, `<cwd>/.daecore/disabled` IS the user
    sentinel. Status must report exactly one installation-wide disable — never
    a synthesized project scope claiming the 'workspace' is also disabled."""
    home_dir = tmp_path / 'userhome'
    daecore_home = home_dir / '.daecore'
    daecore_home.mkdir(parents=True)
    (daecore_home / 'disabled').write_text('', encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(daecore_home))
    monkeypatch.chdir(home_dir)

    with mock.patch(
        'daecore.doctor.live_status.build_snapshot', return_value={'alive': False},
    ):
        code, obj = _run_json(dc.cmd_status, _status_args())

    assert code == exit_codes.OK
    assert obj['user']['disabled'] is True
    assert obj['project'] == {
        'disabled': None, 'sentinel_path': None, 'sentinel_state': None,
        'project_root': None,
    }
    assert not any('individually disabled' in note for note in obj['notes'])


def test_status_inside_registered_workspace_reports_the_workspace_root(
    tmp_path, monkeypatch,
):
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
    repo = tmp_path / 'repo'
    sub = repo / 'src' / 'pkg'
    sub.mkdir(parents=True)
    register_workspace(WorkspaceEntry(
        workspace_id='ws-statusroot',
        display_name='repo',
        root_path=str(repo),
    ))
    monkeypatch.chdir(sub)

    with mock.patch(
        'daecore.doctor.live_status.build_snapshot', return_value={'alive': False},
    ):
        code, obj = _run_json(dc.cmd_status, _status_args())

    assert code == exit_codes.OK
    # The scope reports the OWNING workspace's root, not the bare cwd.
    assert obj['project']['project_root'] == str(repo.resolve())
    assert obj['project']['sentinel_state'] == 'enabled'


def test_status_names_an_unreadable_registry_without_inventing_project_scope(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry_cached',
        lambda: (_ for _ in ()).throw(ValueError('registry_version 99 is unsupported')),
    )

    with mock.patch(
        'daecore.doctor.live_status.build_snapshot', return_value={'alive': False},
    ):
        code, obj = _run_json(dc.cmd_status, _status_args())

    assert code == exit_codes.OK
    assert obj['project']['project_root'] is None
    assert any(
        'workspace registry unreadable' in note
        and 'registry_version 99 is unsupported' in note
        for note in obj['notes']
    )
