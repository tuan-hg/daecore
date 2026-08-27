"""Refresh behavior for an installed index with no corpus workspaces."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore import storage
from daecore.cli import retrieval_commands as retrieval
from daecore.cli.retrieval_commands.refresh import (
    _memory_only_global_index_exists,
)


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))


def _config(tmp_path):
    return SimpleNamespace(index_path=tmp_path / "index.db", sources=())


def test_refresh_all_rebuilds_an_existing_memory_only_index(
    monkeypatch, tmp_path,
):
    """Package migration reaches the global builder without corpus roots."""
    config = _config(tmp_path)
    conn = storage.open_db(config.index_path)
    storage.init_schema(conn)
    conn.commit()
    conn.close()
    monkeypatch.setattr(retrieval, "_load_config", lambda _args: config)
    monkeypatch.setattr(retrieval, "_hard_refresh_required", lambda _cfg: False)
    monkeypatch.setattr(
        retrieval, "_complete_interrupted_publication",
        lambda _cfg, _registry: None,
    )
    monkeypatch.setattr(
        "daecore.cli.retrieval_commands.refresh._render_refresh_preflight",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice", lambda: None,
    )
    calls: list[str] = []
    from daecore.retrieval import indexer

    monkeypatch.setattr(
        indexer, "build_global_index",
        lambda _cfg, _registry: calls.append("global")
        or {"chunk_count": 0, "memory_rows": 1},
    )

    rc = retrieval.cmd_refresh(SimpleNamespace(
        incremental=False, reembed_only=False, rebuild_global=True,
    ))

    assert rc == 0
    assert calls == ["global"]


def test_memory_only_refresh_gate_refuses_unowned_corpus_rows(tmp_path):
    """A lost registry must not turn corpus rows into disposable state."""
    from tests._helpers.chunks import projected_chunk

    config = _config(tmp_path)
    conn = storage.open_db(config.index_path)
    storage.init_schema(conn, embed_dim=3)
    storage.insert_chunk(
        conn,
        chunk=projected_chunk(workspace_id="ws-lost"),
        embedding=[1.0, 0.0, 0.0],
        now_epoch=1,
    )
    conn.commit()
    conn.close()

    assert _memory_only_global_index_exists(config) is False
