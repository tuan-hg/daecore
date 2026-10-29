from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.config import ArchiveConfig
from daecore.retrieval.projection import archive_rules, detect_corpus_state, project_sources
from daecore.storage.index.schema import (
    stable_atom_identity,
    stable_source_uid,
)


def test_source_and_atom_identities_bind_workspace_path_and_ordinal() -> None:
    source_uid = stable_source_uid("ws-test", "docs/guide.md")
    assert source_uid == stable_source_uid("ws-test", "docs\\guide.md")
    assert source_uid != stable_source_uid("ws-other", "docs/guide.md")

    first = stable_atom_identity(source_uid, "Setup", 0)
    assert first != stable_atom_identity(source_uid, "Setup", 1)


@pytest.mark.parametrize(
    ("source_path", "document_sealed", "source_sealed", "patterns", "expected"),
    [
        ("docs/archive/old.md", False, False, (), ("sealed", "path_segment")),
        ("docs/Archived/old.md", False, False, (), ("sealed", "path_segment")),
        ("docs/archives/current.md", False, False, (), ("live", None)),
        ("docs/archive-notes.md", False, False, (), ("live", None)),
        ("docs/live.md", True, False, (), ("sealed", "banner")),
        ("docs/live.md", False, True, (), ("sealed", "source")),
        ("history/old.md", False, False, ("history/",), ("sealed", "pattern")),
        ("docs/promoted.md", False, False, (), ("live", None)),
        # A `!` line matching the file itself beats every automatic rule...
        ("docs/archive/keep.md", True, True, ("!docs/archive/keep.md",), ("live", None)),
        # ...but, as in git, never reaches inside a folder another line seals.
        ("notes/keep.md", False, False, ("notes/", "!notes/keep.md"), ("sealed", "pattern")),
        ("notes/keep.md", False, False, ("notes/*", "!notes/keep.md"), ("live", None)),
    ],
)
def test_corpus_state_detection_is_deterministic(
    tmp_path,
    source_path: str,
    document_sealed: bool,
    source_sealed: bool,
    patterns: tuple[str, ...],
    expected: tuple[str, str | None],
) -> None:
    archive = archive_rules(SimpleNamespace(repo_root=tmp_path, archive=ArchiveConfig(patterns=patterns)))
    assert detect_corpus_state(
        source_path,
        document_sealed=document_sealed,
        source_sealed=source_sealed,
        archive=archive,
    ) == expected


def test_project_sources_preserves_first_seen_group_order() -> None:
    calls: list[tuple[str, list[str]]] = []

    class _Projector:
        def project_source(self, chunks, source, **policy):
            calls.append((source.name, [chunk["content"] for chunk in chunks]))
            return list(chunks)

    chunks = [
        {"workspace_id": "ws", "source": "alpha", "source_path": "a.md", "content": "a1"},
        {"workspace_id": "ws", "source": "beta", "source_path": "b.md", "content": "b1"},
        {"workspace_id": "ws", "source": "alpha", "source_path": "a.md", "content": "a2"},
    ]

    projected = project_sources(
        _Projector(),
        chunks,
        [SimpleNamespace(name="alpha"), SimpleNamespace(name="beta")],
    )

    assert calls == [("alpha", ["a1", "a2"]), ("beta", ["b1"])]
    assert [chunk["content"] for chunk in projected] == ["a1", "a2", "b1"]
