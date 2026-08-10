"""Ownership boundaries for uninstall and legacy project-scope cleanup."""
import json
import os
from pathlib import Path

import pytest

from daecore.cli import exit_codes
from daecore.cli.setup_commands import cmd_uninstall
from daecore.setup.merge import SetupError
from daecore.setup.uninstall import apply_uninstall, build_uninstall_plan
from tests.setup.test_uninstall import (
    _never_stop_daemon,
    _seed_install,
    _uninstall_args,
)


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    else:
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'xdg-state'))
    return home


def test_uninstall_matches_stripped_hooks_by_exact_path_and_event(
    fake_home, tmp_path,
):
    project = tmp_path / 'project'
    project.mkdir()
    settings = fake_home / '.claude' / 'settings.json'
    settings.parent.mkdir(parents=True, exist_ok=True)
    owned_script = (
        fake_home / '.claude' / 'hooks' / 'session'
        / 'session-start-daecore-daemon.js'
    ).as_posix()
    foreign_script = (
        tmp_path / 'plugin' / 'session-start-daecore-daemon.js'
    ).as_posix()
    settings.write_text(json.dumps({
        'hooks': {
            'SessionStart': [
                {'hooks': [{'type': 'command', 'command': f'node "{owned_script}"'}]},
                {'hooks': [{'type': 'command', 'command': f'node "{foreign_script}"'}]},
            ],
            'PostToolUse': [
                {'hooks': [{'type': 'command', 'command': f'node "{owned_script}"'}]},
            ],
        },
    }, indent=2), encoding='utf-8')

    apply_uninstall(build_uninstall_plan(project, scope='user'), dry_run=False)

    hooks = json.loads(settings.read_text(encoding='utf-8'))['hooks']
    assert hooks['SessionStart'] == [
        {'hooks': [{'type': 'command', 'command': f'node "{foreign_script}"'}]},
    ]
    assert hooks['PostToolUse'] == [
        {'hooks': [{'type': 'command', 'command': f'node "{owned_script}"'}]},
    ]


def test_project_scope_rooted_at_the_user_home_is_refused(fake_home, tmp_path):
    """From the home directory, `<project_root>/.claude` IS `~/.claude` — a
    project-scoped plan there would dismantle the user-scope install while
    claiming to leave it alone."""
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)

    with pytest.raises(SetupError, match='user-scope install'):
        build_uninstall_plan(fake_home, scope='project')

    # The user-scope artefacts stayed exactly as installed.
    assert (fake_home / '.cursor' / 'rules' / '00-daecore-memory-layer.mdc').exists()


def test_cli_reports_project_home_refusal_without_a_crash_log(
    fake_home, capsys,
):
    rc = cmd_uninstall(_uninstall_args(
        fake_home,
        scope='project',
        dry_run=True,
    ))

    assert rc == exit_codes.FAILED
    rendered = capsys.readouterr()
    assert 'uninstall refused' in rendered.err
    assert 'unexpected error' not in rendered.err
    assert 'cli-crash.log' not in rendered.err


def test_full_uninstall_from_home_omits_only_the_duplicate_project_half(
    fake_home, tmp_path,
):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)

    items = build_uninstall_plan(fake_home, scope='all')

    paths = {item.target_path for item in items}
    assert fake_home / '.claude' / 'settings.json' in paths
    assert fake_home / '.cursor' / 'rules' / '00-daecore-memory-layer.mdc' in paths
    assert fake_home / 'AGENTS.md' not in paths


@pytest.mark.parametrize('purge', [False, True])
def test_cli_dry_run_from_home_reports_the_full_plan_without_crashing(
    fake_home, tmp_path, monkeypatch, purge,
):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    _never_stop_daemon(monkeypatch)

    rc = cmd_uninstall(_uninstall_args(
        fake_home,
        dry_run=True,
        purge=purge,
        yes=False,
    ))

    assert rc == exit_codes.OK
    assert (fake_home / '.cursor' / 'rules' / '00-daecore-memory-layer.mdc').exists()


def test_detect_project_scope_artefacts_never_claims_the_user_home(
    fake_home, tmp_path,
):
    """Setup's legacy auto-repair sweeps "project-scope copies" — run from the
    home directory those candidate paths ARE the user-scope install, so the
    detector must claim nothing there."""
    from daecore.setup.detection import detect_project_scope_artefacts

    hook = fake_home / '.claude' / 'hooks' / 'session' / 'session-start-daecore-daemon.js'
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text('// installed user-scope hook\n', encoding='utf-8')

    assert detect_project_scope_artefacts(fake_home) == []
    # A genuine project root still detects its copies.
    project_hook = (
        tmp_path / 'proj' / '.claude' / 'hooks' / 'session'
        / 'session-start-daecore-daemon.js'
    )
    project_hook.parent.mkdir(parents=True)
    project_hook.write_text('// stray project copy\n', encoding='utf-8')
    assert detect_project_scope_artefacts(tmp_path / 'proj') == [project_hook]
