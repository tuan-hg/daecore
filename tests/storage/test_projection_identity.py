from __future__ import annotations

from types import SimpleNamespace

from daecore.retrieval.projection import project_sources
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
