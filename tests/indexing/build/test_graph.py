from __future__ import annotations

from types import SimpleNamespace

from daecore import storage
from daecore.retrieval.build.graph import rebuild_references


def test_graph_rebuild_reads_and_commits_bounded_windows(tmp_path, monkeypatch):
    conn = storage.open_db(tmp_path / "candidate.db")
    storage.init_schema(conn, embed_dim=4)
    workspace_id = "ws-a"
    chunks = []
    for index in range(3):
        chunk = {
            "source": "docs",
            "source_path": f"docs/{index}.md",
            "section_path": "Section",
            "content": f"reference {index}",
            "workspace_id": workspace_id,
        }
        storage.stage_chunk(conn, chunk=chunk, now_epoch=1)
        chunks.append(chunk)
    conn.commit()

    seen: list[str] = []
    registry_inputs: list[list] = []

    def _registry(repo_root, indexed_files):
        del repo_root
        registry_inputs.append(list(indexed_files))
        return {"ref": "docs/target.md"}

    monkeypatch.setattr(
        "daecore.graph.extract.build_reference_registry",
        _registry,
    )
    monkeypatch.setattr(
        "daecore.graph.extract.compile_patterns", lambda graph: ("compiled",)
    )

    def _extract(content, registry, compiled):
        del registry, compiled
        seen.append(content)
        return [("docs/target.md", "code", 1.0)]

    monkeypatch.setattr("daecore.graph.extract.extract_references", _extract)
    frozen_paths = [tmp_path / "docs" / "0.md"]
    monkeypatch.setattr(
        "daecore.retrieval.build.graph._planned_paths",
        lambda config, source: frozen_paths,
    )
    config = SimpleNamespace(
        repo_root=tmp_path,
        sources=[SimpleNamespace(name="docs")],
        graph=SimpleNamespace(enabled=True, patterns=["ref"]),
    )
    prepared = SimpleNamespace(
        entry=SimpleNamespace(workspace_id=workspace_id),
        config=config,
    )

    count = rebuild_references(conn, (prepared,), batch_size=1)

    assert count == 3
    assert registry_inputs == [frozen_paths]
    assert seen == ["reference 0", "reference 1", "reference 2"]
    assert conn.execute("SELECT COUNT(*) FROM chunk_references").fetchone()[0] == 3
