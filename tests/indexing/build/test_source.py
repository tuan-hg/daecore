from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from daecore.auto_init.walker import DiscoveryContentSnapshotStore
from daecore.retrieval.build import source as build_source
from daecore.retrieval.build.source import logical_windows


def test_logical_windows_never_split_section_fragments():
    chunks = [
        {
            "source_path": "docs/a.md",
            "section_path": "Large (part 2/2)",
            "content": "second",
        },
        {
            "source_path": "docs/a.md",
            "section_path": "Large (part 1/2)",
            "content": "first",
        },
        {
            "source_path": "docs/a.md",
            "section_path": "Other",
            "content": "other",
        },
    ]

    windows = list(logical_windows(chunks, max_groups=1))

    assert [[item["content"] for item in window] for window in windows] == [
        ["first", "second"],
        ["other"],
    ]


def test_file_completion_follows_its_last_durable_window(monkeypatch, tmp_path):
    source_file = tmp_path / "large.md"
    source_file.write_text("unused", encoding="utf-8")
    source = SimpleNamespace(name="docs", parser="markdown")
    config = SimpleNamespace(
        repo_root=tmp_path,
        sources=(source,),
        discovery_content_snapshot_store=None,
    )
    chunks = [
        {"content": "first", "source_path": "large.md", "section_path": "One"},
        {"content": "second", "source_path": "large.md", "section_path": "Two"},
    ]
    events: list[str] = []
    monkeypatch.setattr(build_source, "_planned_paths", lambda *_: (source_file,))
    monkeypatch.setattr(
        "daecore.retrieval.indexer._parse_source_path",
        lambda *_: (chunks, SimpleNamespace(status="ok")),
    )

    windows = build_source.iter_workspace_chunk_windows(
        config,
        include_auto=True,
        enrich=False,
        max_groups=1,
        on_started=lambda *_: events.append("started"),
        on_parsed=lambda *_: events.append("parsed"),
        on_completed=lambda *_: events.append("completed"),
    )

    assert next(windows)[0]["content"] == "first"
    assert events == ["started", "parsed"]
    assert next(windows)[0]["content"] == "second"
    assert events == ["started", "parsed"]
    with pytest.raises(StopIteration):
        next(windows)
    assert events == ["started", "parsed", "completed"]


def test_planned_file_count_matches_source_occurrences(monkeypatch, tmp_path):
    sources = (
        SimpleNamespace(name="one", parser="markdown"),
        SimpleNamespace(name="two", parser="auto"),
    )
    config = SimpleNamespace(repo_root=tmp_path, sources=sources)
    monkeypatch.setattr(
        build_source,
        "_planned_paths",
        lambda _config, source: ("a", "b") if source.name == "one" else ("c",),
    )

    assert build_source.count_planned_source_files(config) == 3


def test_induction_preserves_existing_sidecar_when_no_chunk_has_parser_trace(
    monkeypatch,
    tmp_path,
) -> None:
    from daecore.parsers import inducer

    source_file = tmp_path / "legacy.md"
    source_file.write_text("legacy parser content", encoding="utf-8")
    config = SimpleNamespace(
        repo_root=tmp_path,
        sources=(SimpleNamespace(name="legacy", parser="markdown"),),
        discovery_content_snapshot_store=SimpleNamespace(
            source_inventory_for=lambda _name: (
                SimpleNamespace(rel_path="legacy.md", sha256="a" * 64),
            )
        ),
        induce=SimpleNamespace(
            enabled=True,
            reinduce_on_index=True,
            confidence_threshold=0.8,
            min_corpus_size=1,
        ),
    )
    emitted: list[object] = []
    monkeypatch.setattr(build_source, "_planned_paths", lambda *_: (source_file,))
    monkeypatch.setattr(
        build_source,
        "iter_workspace_chunk_windows",
        lambda *args, **kwargs: iter(
            [[{"content": "legacy", "source_path": "legacy.md"}]]
        ),
    )
    monkeypatch.setattr(inducer, "should_reinduce", lambda *args, **kwargs: (True, "changed"))
    monkeypatch.setattr(inducer, "emit_sidecar", lambda *args, **kwargs: emitted.append(kwargs))

    changed = build_source.run_incremental_induction(
        config,
        include_auto=True,
        max_groups=10,
    )

    assert changed is False
    assert emitted == []


def test_induction_signature_and_parse_use_the_same_frozen_revision(
    monkeypatch,
    tmp_path,
) -> None:
    from daecore.parsers import inducer

    source_file = tmp_path / "auto.md"
    source_file.write_text("admitted bytes", encoding="utf-8")
    store = DiscoveryContentSnapshotStore()
    store.freeze_source_plan(tmp_path, {"auto": (source_file,)})
    config = SimpleNamespace(
        repo_root=tmp_path,
        sources=(SimpleNamespace(name="auto", parser="auto"),),
        discovery_content_snapshot_store=store,
        induce=SimpleNamespace(
            enabled=True,
            reinduce_on_index=True,
            confidence_threshold=0.8,
            min_corpus_size=1,
        ),
    )
    signatures: list[str] = []
    learned: list[str] = []

    def _should_reinduce(_root, *, current_signature):
        signatures.append(current_signature)
        return True, "changed"

    class _Accumulator:
        config = SimpleNamespace()

        def __init__(self, *, config):
            self.config = config

        def add(self, _shape, chunks):
            learned.extend(chunk["content"] for chunk in chunks)

        def finish(self):
            return [], []

    monkeypatch.setattr(inducer, "should_reinduce", _should_reinduce)
    monkeypatch.setattr(inducer, "InductionAccumulator", _Accumulator)
    monkeypatch.setattr(inducer, "emit_sidecar", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "daecore.retrieval.indexer._group_chunks_by_shape",
        lambda chunks: {"shape": chunks},
    )

    source_file.write_text("new live bytes", encoding="utf-8")
    snapshot = store.snapshot_for(tmp_path, source_file)
    assert snapshot is not None
    fingerprint = store.source_inventory_for("auto")[0]
    expected_signature = "sha256:" + hashlib.sha256(
        json.dumps(
            [("auto", fingerprint.rel_path, fingerprint.sha256)],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    monkeypatch.setattr(
        build_source,
        "iter_workspace_chunk_windows",
        lambda *args, **kwargs: iter(
            [[{"content": snapshot.read_text(encoding="utf-8"), "parser_trace": {}}]]
        ),
    )
    try:
        assert build_source.run_incremental_induction(
            config,
            include_auto=True,
            max_groups=10,
        ) is True
    finally:
        store.close()

    assert learned == ["admitted bytes"]
    assert signatures == [expected_signature]
