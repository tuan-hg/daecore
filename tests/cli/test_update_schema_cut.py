"""The current updater has no configuration-compatibility subprocess."""
import importlib.util

import pytest

from daecore.cli import update_commands


def test_retired_configuration_bridge_module_is_absent() -> None:
    assert importlib.util.find_spec('daecore.cli.config_migrate') is None


def test_update_preflight_rejects_an_old_authority(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    (tmp_path / 'daecore.toml').write_text(
        'schema_version = 1\n', encoding='utf-8',
    )

    with pytest.raises(
        update_commands._ConfigUnavailableError,
        match='requires configuration schema_version = 2',
    ):
        update_commands._index_embedding_identity()


def test_update_preflight_accepts_retired_settings_without_saving(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    active = tmp_path / 'daecore.toml'
    original = b'schema_version=2\n[fusion]\nmode="rrf"\n'
    active.write_bytes(original)

    assert update_commands._index_embedding_identity() is None
    assert active.read_bytes() == original
    assert not (tmp_path / 'daecore.toml.last-valid').exists()
