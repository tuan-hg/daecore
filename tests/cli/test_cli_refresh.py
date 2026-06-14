"""CLI tests for `daecore refresh` mode selection."""

from __future__ import annotations

from types import SimpleNamespace

from daecore.cli import retrieval


def test_cmd_refresh_uses_incremental_builder_when_requested(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    calls: list[str] = []
    cfg = SimpleNamespace(index_path=tmp_path / "index.db", sources=(), is_global=False)
    args = SimpleNamespace(incremental=True)

    monkeypatch.setattr(retrieval, "_load_config", lambda _args: cfg)
    monkeypatch.setattr(
        "daecore.inference.accelerator.accelerator_notice",
        lambda: None,
    )

    from daecore.retrieval import indexer

    monkeypatch.setattr(
        indexer,
        "build_index",
        lambda _cfg: calls.append("full")
        or {"chunk_count": 0, "cached": 0, "embedded": 0},
    )
    monkeypatch.setattr(
        indexer,
        "build_index_incremental",
        lambda _cfg: calls.append("incremental")
        or {
            "chunk_count": 4,
            "cached": 3,
            "embedded": 1,
            "updated_files": 1,
            "deleted_files": 0,
            "mode": "incremental",
        },
        raising=False,
    )

    assert retrieval.cmd_refresh(args) == 0

    captured = capsys.readouterr()
    assert calls == ["incremental"]
    assert "updated_files=1" in captured.out
    assert "mode=incremental" in captured.out
