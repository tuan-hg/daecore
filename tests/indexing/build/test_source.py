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
            "metadata": {"classification_group": "generated-section"},
        },
        {
            "source_path": "docs/a.md",
            "section_path": "Large (part 1/2)",
            "content": "first",
            "metadata": {"classification_group": "generated-section"},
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
    monkeypatch.setattr(
        "daecore.retrieval.build.source.parse_source_path",
        lambda *_: (chunks, SimpleNamespace(status="ok")),
    )

    windows = build_source.iter_workspace_chunk_windows(
        config,
        source_plan=((source, (source_file,)),),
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


def test_planned_file_count_matches_source_occurrences(tmp_path):
    from daecore.config import SourceConfig

    for name in ('a.md', 'b.md', 'c.txt'):
        (tmp_path / name).write_text('content', encoding='utf-8')
    sources = (
        SourceConfig(name="one", path=".", files=("/*.md",), parser="markdown"),
        SourceConfig(name="two", path=".", files=("/*.txt",), parser="auto"),
    )
    config = SimpleNamespace(repo_root=tmp_path, sources=sources)

    assert build_source.count_planned_source_files(config) == 3
