from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.retrieval.projection import detect_corpus_state, project_sources
from daecore.storage.index.schema import (
    passage_content_hash,
    stable_atom_identity,
    stable_qrel_target_id,
    stable_source_uid,
)


def test_stable_identity_helpers_separate_source_content_and_projection() -> None:
    source_uid = stable_source_uid("ws-test", "docs/guide.md")
    assert source_uid == stable_source_uid("ws-test", "docs\\guide.md")
    assert source_uid != stable_source_uid("ws-other", "docs/guide.md")

    first = stable_atom_identity(source_uid, "Setup", 0)
    assert first == stable_atom_identity(source_uid, "Setup", 0)
    assert first != stable_atom_identity(source_uid, "Setup", 1)
    assert passage_content_hash("  A\r\nB  ") == passage_content_hash("A\nB")
    passage_hash = passage_content_hash("A\nB")
    revision = "a" * 64
    corpus_target = stable_qrel_target_id(
        source_uid=source_uid,
        revision_occurrence_id=revision,
        atom_identity=first,
        passage_hash=passage_hash,
    )
    memory_target = stable_qrel_target_id(
        source_uid="b" * 64,
        revision_occurrence_id=revision,
        atom_identity="c" * 64,
        passage_hash=passage_hash,
        memory_id="mem-1",
        correction_revision_identity="d" * 64,
    )
    assert len(corpus_target) == 64
    assert corpus_target != memory_target
    with pytest.raises(ValueError, match="SHA-256 hex"):
        stable_qrel_target_id(
            source_uid="z" * 64,
            revision_occurrence_id=revision,
            atom_identity=first,
            passage_hash=passage_hash,
        )


@pytest.mark.parametrize(
    ("source_path", "document_sealed", "source_sealed", "sealed_globs", "expected"),
    [
        ("docs/archive/old.md", False, False, (), ("sealed", "path_segment")),
        ("docs/Archived/old.md", False, False, (), ("sealed", "path_segment")),
        ("docs/archives/current.md", False, False, (), ("live", None)),
        ("docs/archive-notes.md", False, False, (), ("live", None)),
        ("docs/live.md", True, False, (), ("sealed", "banner")),
        ("docs/live.md", False, True, (), ("sealed", "source")),
        ("history/old.md", False, False, ("history/**",), ("sealed", "source_glob")),
        ("docs/promoted.md", False, False, (), ("live", None)),
    ],
)
def test_corpus_state_detection_is_deterministic(
    source_path: str,
    document_sealed: bool,
    source_sealed: bool,
    sealed_globs: tuple[str, ...],
    expected: tuple[str, str | None],
) -> None:
    assert detect_corpus_state(
        source_path,
        document_sealed=document_sealed,
        source_sealed=source_sealed,
        sealed_globs=sealed_globs,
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
