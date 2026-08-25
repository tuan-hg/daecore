"""Pre-activation proof runs in the candidate against the live installation."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon import update


def test_probe_checks_server_before_dependencies(tmp_path, monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr('subprocess.run', fake_run)
    update.validate_runtime_candidate(tmp_path / 'candidate')

    assert len(calls) == 2
    assert calls[0][0][1] == '-c'
    assert '_load_daemon_config()' in calls[0][0][2]
    assert 'mcp.server.mcpserver' in calls[0][0][2]
    assert calls[1][0][-3:] == ['-m', 'pip', 'check']


def test_probe_uses_live_home_without_source_import_overrides(
    tmp_path, monkeypatch,
) -> None:
    live_home = tmp_path / 'established-home'
    live_home.mkdir()
    (live_home / 'daecore.toml').write_text(
        'schema_version = 2\n', encoding='utf-8',
    )
    (live_home / 'config.toml').write_text(
        'registry_version = 1\n', encoding='utf-8',
    )
    monkeypatch.setenv('DAECORE_HOME', str(live_home))
    monkeypatch.setenv('PYTHONPATH', 'C:/wrong/source')
    monkeypatch.setenv('PYTHONHOME', 'C:/wrong/home')
    environments = []

    def fake_run(_command, **kwargs):
        environments.append(kwargs['env'])
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr('subprocess.run', fake_run)
    update.validate_runtime_candidate(tmp_path / 'candidate')

    assert [Path(env['DAECORE_HOME']) for env in environments] == [
        live_home, live_home,
    ]
    assert all('PYTHONPATH' not in env for env in environments)
    assert all('PYTHONHOME' not in env for env in environments)


def test_probe_reports_dependency_failure(tmp_path, monkeypatch) -> None:
    results = iter((
        SimpleNamespace(returncode=0, stdout='', stderr=''),
        SimpleNamespace(
            returncode=1,
            stdout='broken-package requires missing-dependency',
            stderr='',
        ),
    ))
    monkeypatch.setattr('subprocess.run', lambda *_args, **_kwargs: next(results))

    with pytest.raises(RuntimeError, match='broken-package requires'):
        update.validate_runtime_candidate(tmp_path / 'candidate')
