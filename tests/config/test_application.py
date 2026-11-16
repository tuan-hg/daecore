from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.config import (
    AUTHORITY_GEOMETRY_HASH_META,
    hard_refresh_required,
    inspect_config_application,
    load_authority_document,
    load_config,
    semantic_group_identities,
    startup_refresh_required,
    write_runtime_config_stamp,
    write_setup_config_stamp,
)
from daecore.paths import home
from daecore.workspace.registry import WorkspaceEntry, register_workspace
from tests._authority_fixtures import write_authority


def _install(tmp_path, monkeypatch, *, top_level: str = ''):
    install_home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(install_home))
    root = tmp_path / 'repo'
    root.mkdir(exist_ok=True)
    register_workspace(WorkspaceEntry(
        workspace_id='ws-a',
        display_name='a',
        root_path=str(root),
    ))
    write_authority(
        install_home,
        workspace_ids=('ws-a',),
        top_level=top_level,
    )
    return install_home


def _stamp_runtime_and_setup():
    doc = load_authority_document()
    assert write_runtime_config_stamp(doc)
    assert write_setup_config_stamp(
        semantic_group_identities(doc)['setup']
    )


def _boot_under_other_geometry(install_home):
    """The daemon last booted under another geometry, as before an update
    that changed a model."""
    stamp = install_home / 'runtime-config-stamp.json'
    payload = json.loads(stamp.read_text(encoding='utf-8'))
    payload['geometry_hash'] = 'f' * 64
    stamp.write_text(json.dumps(payload), encoding='utf-8')


def _serve_generation(monkeypatch, config, config_hash, geometry_hash):
    """Stand in for a served generation stamped with these identities."""
    from daecore.storage.index import connections, metadata

    served = Path(config.index_path)
    served.parent.mkdir(parents=True, exist_ok=True)
    served.write_bytes(b'')
    meta = {'config_hash': config_hash, AUTHORITY_GEOMETRY_HASH_META: geometry_hash}
    monkeypatch.setattr(
        connections, 'open_db_readonly',
        lambda *_args, **_kwargs: SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(metadata, 'get_meta', lambda _conn, key: meta.get(key))


def test_a_moved_home_still_serves_the_index_it_published(monkeypatch, tmp_path):
    """A relocation renames or copies the whole home, index included. If the identity the index
    was published under named the home's location, the service would refuse to start in the new
    folder until a full rebuild."""
    install_home = _install(tmp_path, monkeypatch)
    _stamp_runtime_and_setup()
    published = load_config()
    moved = tmp_path / 'elsewhere' / 'daecore'
    moved.parent.mkdir()
    install_home.rename(moved)
    monkeypatch.setenv('DAECORE_HOME', str(moved))

    config = load_config()
    _serve_generation(monkeypatch, config, published.registry_signature, published.authority_geometry_hash)
    assert Path(config.index_path).parent == moved
    assert config.authority_geometry_hash == published.authority_geometry_hash
    assert hard_refresh_required(config) is False
    assert startup_refresh_required(config) is False


def test_hard_change_names_refresh_not_sync(monkeypatch, tmp_path):
    _install(tmp_path, monkeypatch)
    _stamp_runtime_and_setup()
    config = load_config()
    _serve_generation(monkeypatch, config, 'old-config', 'old-geometry')

    status = inspect_config_application(daemon_running=True)

    assert status.valid is True
    assert status.corpus_pending is True
    assert status.hard_refresh_required is True
    assert status.actions == ('daecore refresh',)
    assert config.authority_geometry_hash != 'old-geometry'


def test_missing_requested_index_is_a_manual_refresh_boundary(
    monkeypatch, tmp_path,
):
    """A missing index cannot look like an ordinary corpus catch-up."""
    _install(tmp_path, monkeypatch)
    _stamp_runtime_and_setup()
    config = load_config()

    assert not config.index_path.exists()
    assert hard_refresh_required(config) is True

    status = inspect_config_application(daemon_running=True)
    assert status.hard_refresh_required is True
    assert status.corpus_pending is True
    assert status.actions == ('daecore refresh',)


@pytest.mark.parametrize('previous', ['absent', 'same', 'other-geometry', 'malformed'])
def test_startup_distinguishes_initial_build_from_unapplied_geometry(monkeypatch, tmp_path, previous):
    install_home = _install(tmp_path, monkeypatch)
    if previous != 'absent':
        _stamp_runtime_and_setup()
    if previous == 'other-geometry':
        _boot_under_other_geometry(install_home)
    elif previous == 'malformed':
        (install_home / 'runtime-config-stamp.json').write_text('null')
    config = load_config()
    assert not config.index_path.exists()
    assert hard_refresh_required(config)
    assert startup_refresh_required(config) is (previous in {'other-geometry', 'malformed'})


@pytest.mark.parametrize('setting', [
    '[daemon]\nkeep_running = true',
    '[query_log]\nenabled = false',
    '[updates]\ncheck = false',
    '[resources]\ngpu_reserve_mb = 768',
])
def test_process_change_requires_restart_only_while_daemon_is_running(
    monkeypatch, tmp_path, setting,
):
    install_home = _install(tmp_path, monkeypatch)
    _stamp_runtime_and_setup()
    write_authority(
        install_home,
        workspace_ids=('ws-a',),
        top_level=setting,
    )
    current = load_config()
    _serve_generation(
        monkeypatch, current, current.registry_signature, current.authority_geometry_hash,
    )

    running = inspect_config_application(daemon_running=True)
    stopped = inspect_config_application(daemon_running=False)

    assert running.restart_required is True
    assert running.actions == ('daecore restart',)
    assert stopped.restart_required is False
    assert stopped.actions == ()
    assert not running.setup_required and not running.corpus_pending
    assert write_runtime_config_stamp(load_authority_document())
    applied = inspect_config_application(daemon_running=True)
    assert not applied.restart_required and applied.actions == ()


def test_published_hard_change_still_requires_the_old_daemon_to_restart(
    monkeypatch, tmp_path,
):
    install_home = _install(tmp_path, monkeypatch)
    _stamp_runtime_and_setup()
    _boot_under_other_geometry(install_home)
    current = load_config()
    _serve_generation(
        monkeypatch, current, current.registry_signature, current.authority_geometry_hash,
    )

    running = inspect_config_application(daemon_running=True)
    stopped = inspect_config_application(daemon_running=False)

    assert running.hard_refresh_required is False
    assert running.restart_required is True
    assert running.actions == ('daecore restart',)
    assert stopped.restart_required is False
    assert stopped.actions == ()


def test_setup_change_uses_its_own_application_receipt(monkeypatch, tmp_path):
    install_home = _install(tmp_path, monkeypatch)
    _stamp_runtime_and_setup()
    write_authority(
        install_home,
        workspace_ids=('ws-a',),
        top_level='[setup.daemon]\nport = 8123',
    )
    current = load_config()
    _serve_generation(
        monkeypatch, current, current.registry_signature, current.authority_geometry_hash,
    )

    status = inspect_config_application(daemon_running=True)

    assert status.setup_required is True
    assert status.restart_required is False
    assert status.actions == ('daecore setup',)


def test_invalid_authority_is_reported_while_commands_keep_the_last_accepted_copy(
    monkeypatch, tmp_path,
):
    _install(tmp_path, monkeypatch)
    active = home() / 'daecore.toml'
    (home() / 'daecore.toml.last-valid').write_bytes(active.read_bytes())
    active.write_text('schema_version = 2\nthis is [not toml', encoding='utf-8')

    status = inspect_config_application(daemon_running=True)

    assert status.valid is False
    assert 'daecore.toml: invalid TOML' in (status.error or '')
    assert status.actions == ('fix ~/.daecore/daecore.toml',)
    assert load_config().config_path == active


def test_corrupt_registry_does_not_blame_the_authority(monkeypatch, tmp_path):
    install_home = _install(tmp_path, monkeypatch)
    (install_home / 'workspaces.toml').write_text(
        'registry_version = [', encoding='utf-8',
    )

    status = inspect_config_application(daemon_running=True)

    assert status.valid is False
    assert 'registry' in (status.error or '').lower()
    assert status.actions == ('daecore doctor',)
