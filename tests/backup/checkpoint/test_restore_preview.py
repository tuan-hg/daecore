"""Restore previews predict index work using the same inputs as execution."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.cli.commands.memory import backup
from daecore.security.key_material import bootstrap_master
from tests.backup.checkpoint._restore_fixtures import (
    _canonical_mutation,
    _config,
    _offline_restore_host,  # noqa: F401
    _project_with,
    _publish_index_bytes,
    _seed_project,
)


@pytest.mark.parametrize('state', ['empty', 'workspace', 'old-index', 'records'])
def test_preview_agrees_with_the_same_restore(tmp_path, monkeypatch, capsys, state):
    destination, checkpoint = tmp_path / 'destination', tmp_path / 'checkpoint'
    key = bootstrap_master(home=destination).key
    monkeypatch.setattr('tests.backup.checkpoint._restore_fixtures.MASTER_KEY', key)
    engine = CanonicalCheckpointEngine(destination, key)
    if state == 'records':
        with _canonical_mutation():
            _seed_project(destination, 'unused', 'retained record')
    engine.create_explicit(checkpoint)
    config = _config(destination)
    if state == 'old-index':
        _publish_index_bytes(config.index_path, b'old', 1)
    if state != 'empty':
        _project_with(monkeypatch, tmp_path, workspaces=state == 'workspace')
    monkeypatch.setattr(backup, 'load_config', lambda: config)
    monkeypatch.setattr(backup, '_checkpoint_engine', lambda cfg: engine)

    def run(*, preview, machine):
        args = SimpleNamespace(path=str(checkpoint), dry_run=preview, yes=not preview, json=machine)
        assert backup.cmd_restore(args) == 0
        output = capsys.readouterr().out
        return json.loads(output) if machine else ' '.join(output.split())

    preview = run(preview=True, machine=True)
    human = run(preview=True, machine=False)
    completed = run(preview=False, machine=True)
    assert preview['ok'] and completed['ok']
    assert preview['manifest_digest'] == completed['manifest_digest']
    assert preview['contains']['records'] == int(state == 'records')
    assert completed['index_rebuilt'] is (state != 'empty')
    assert preview['index_rebuild_required'] is completed['index_rebuilt']
    if state == 'empty':
        assert 'no search index rebuild' in human.lower()
        assert 'rebuilds the search index' not in human
    else:
        assert 'rebuilds the search index' in human
