"""Refresh invokes cleanup unless its emergency stop is set."""
from types import SimpleNamespace

import pytest

from daecore import config as configuration
from daecore import exit_codes
from daecore.cli.commands.retrieval import refresh, refresh_reporting
from daecore.retrieval import rebuild
from daecore.storage import janitor


@pytest.mark.parametrize('disabled', [False, True])
def test_command_respects_artifact_cleanup_stop(tmp_path, monkeypatch, disabled):
    config = SimpleNamespace(index_path=tmp_path / 'index.db', sources=(), resources=configuration.ResourcesConfig())
    registry = SimpleNamespace(workspaces=[object()], enabled_workspaces=lambda: [object()])
    monkeypatch.setattr(configuration, 'hard_refresh_required', lambda _cfg: False)
    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: registry)
    monkeypatch.setattr(rebuild, 'complete_interrupted_publication', lambda *_a: None)
    monkeypatch.setattr(refresh_reporting, 'warn_before_build', lambda _config: None)
    monkeypatch.setattr(rebuild, 'rebuild_index', lambda *_a, **_kw: {'chunk_count': 1})
    if disabled:
        monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
    else:
        monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)
    planned, executed = [], []
    candidate = object()

    def plan(home, *, index_paths):
        planned.append((home, index_paths))
        return candidate

    def execute(value):
        executed.append(value)
        return {'deleted': 0, 'bytes_removed': 0, 'errors': []}

    monkeypatch.setattr(janitor, 'plan_prune', plan)
    monkeypatch.setattr(janitor, 'execute_prune', execute)
    result = refresh.cmd_refresh(SimpleNamespace(rebuild_global=True, _skip_daemon_restart=True),
                                 config_override=config, connected=True)
    assert result == exit_codes.OK
    assert len(planned) == int(not disabled)
    assert executed == ([] if disabled else [candidate])
    if planned:
        assert planned[0][1] == (config.index_path,)
