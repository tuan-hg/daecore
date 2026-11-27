"""Refresh behavior for an installed index with no corpus workspaces."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore import config as configuration
from daecore.cli.commands.retrieval import refresh as retrieval
from daecore.retrieval.rebuild import (
    memory_only_index_exists,
)
from daecore.storage.index import chunk_projection, connections

pytestmark = pytest.mark.usefixtures('isolated_daecore_home')


def _config(tmp_path):
    from dataclasses import replace

    from daecore.paths import home
    from tests._authority_fixtures import write_authority

    home().mkdir(exist_ok=True)
    write_authority(home())
    return replace(configuration.load_config(), index_path=tmp_path / 'index.db')


def test_refresh_all_rebuilds_an_existing_memory_only_index(
    monkeypatch, tmp_path,
):
    """Package migration reaches the global builder without corpus roots."""
    config = _config(tmp_path)
    conn = connections.open_db(config.index_path)
    chunk_projection.init_schema(conn)
    conn.commit()
    conn.close()
    monkeypatch.setattr(configuration, "load_config", lambda: config)
    monkeypatch.setattr(configuration, "hard_refresh_required", lambda _cfg: False)
    monkeypatch.setattr(
        'daecore.retrieval.rebuild.complete_interrupted_publication',
        lambda _cfg, _registry: None,
    )
    monkeypatch.setattr(
        "daecore.cli.commands.retrieval.refresh_reporting.preflight",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice", lambda: None,
    )
    calls = []
    from daecore.retrieval import rebuild

    monkeypatch.setattr(
        rebuild, "build_global_index",
        lambda _cfg, _registry, *, cold, **options: calls.append(("global", cold))
        or {"chunk_count": 0, "memory_rows": 1},
    )

    rc = retrieval.cmd_refresh(SimpleNamespace(
        incremental=False, rebuild_global=True,
    ))

    assert rc == 0
    assert calls == [("global", False)]


@pytest.mark.parametrize('population', ['chunk', 'overflow_parent', 'file_without_passages'])
def test_memory_only_refresh_gate_refuses_unowned_corpus_rows(tmp_path, population):
    """A lost registry must not turn corpus rows into disposable state."""
    from tests._helpers.chunks import projected_chunk

    config = _config(tmp_path)
    conn = connections.open_db(config.index_path)
    chunk_projection.init_schema(conn, embed_dim=3)
    chunk = projected_chunk('abcdefghijk', workspace_id="ws-lost")
    if population == 'chunk':
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0, 0.0, 0.0], now_epoch=1)
    elif population == 'file_without_passages':
        from daecore.storage.index import file_ledger

        # A workspace whose files are all waiting or left out stores no passages, yet it is corpus all the same.
        file_ledger.write_files(conn, [file_ledger.LedgerFile('ws-lost', 'docs/waiting.md', 'discovered')])
    else:
        from daecore.chunking.geometry import HybridChunkGeometry
        from tests._helpers.chunk_geometry import CharacterCounter

        counter = CharacterCounter(identity='test-character-counter')
        geometry = HybridChunkGeometry(counter=counter, max_total_tokens=8).project([chunk])
        assert len(geometry.overflow_parents) == 1
        chunk_projection.stage_chunk_parent(conn, chunk=geometry.overflow_parents[0], now_epoch=1)
    conn.commit()
    conn.close()

    assert memory_only_index_exists(config) is False
    from daecore.retrieval.rebuild import rebuild_in_maintenance
    from daecore.workspace.registry import load_registry

    before = config.index_path.read_bytes()
    with pytest.raises(RuntimeError, match='workspace registry is absent'):
        rebuild_in_maintenance(config, before_publish=lambda _target: None, registry_override=load_registry())
    assert config.index_path.read_bytes() == before
