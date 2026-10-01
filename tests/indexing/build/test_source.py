from __future__ import annotations

from types import SimpleNamespace

import pytest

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
        "daecore.retrieval.build.source._parse_source_path",
        lambda *_: (chunks, SimpleNamespace(status="ok")),
    )

    windows = build_source.iter_workspace_chunk_windows(
        config,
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
