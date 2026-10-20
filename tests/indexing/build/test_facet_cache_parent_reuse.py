from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.retrieval import freshness
from daecore.retrieval.build import facets
from daecore.storage.index import chunk_projection, connections, metadata
from tests._helpers.chunk_geometry import character_geometry
from tests._helpers.chunks import make_chunk, project_chunks


@pytest.mark.parametrize("stored_contract", ["missing", "older", "current"])
def test_scoped_facet_cache_requires_the_current_grouping_contract(tmp_path, stored_contract):
    current = freshness.build_contract_meta_values(character_geometry())["facet_contract_version"]
    serving = connections.open_db(tmp_path / "serving.db")
    try:
        chunk_projection.init_schema(serving, embed_dim=3)
        chunk = make_chunk("Independent record", source="docs", source_path="records.md",
                           section_path="Repeated heading", workspace_id="workspace-a")
        project_chunks([chunk], source_name="docs")
        chunk.update(classifier_version="classifier-v1", tau_version="tau-v1",
                     content_types=["mechanism"], facet_posteriors={"mechanism": 0.9})
        chunk_projection.insert_chunk(serving, chunk=chunk, embedding=[0.0] * 3, now_epoch=1)
        if stored_contract != "missing":
            metadata.set_meta(serving, "facet_contract_version",
                              current if stored_contract == "current" else str(int(current) - 1))
        serving.commit()
        cache = freshness.read_existing_facets(serving, workspace_id="workspace-a", source_path="records.md")
        assert bool(cache) == (stored_contract == "current")
        if cache:
            assert {stamp.classifier_version for stamp in cache.values()} == {"classifier-v1"}
    finally:
        serving.close()


def test_facet_cache_reuses_retained_overflow_parent(tmp_path) -> None:
    serving = connections.open_db(tmp_path / "serving.db")
    chunk_projection.init_schema(serving, embed_dim=3)
    chunk = make_chunk(
        "canonical parent body",
        source="lessons",
        source_path="docs/large.md",
        section_path="Large",
        workspace_id="workspace-a",
    )
    project_chunks([chunk], source_name="lessons")
    parent = character_geometry(limit=8).project([chunk]).overflow_parents[0]
    parent.update(
        classifier_version="classifier-v1",
        tau_version="tau-v1",
        content_types=["mechanism"],
        facet_posteriors={"mechanism": 0.9},
    )
    chunk_projection.stage_chunk_parent(serving, chunk=parent, now_epoch=1)
    metadata.set_meta(serving, "facet_semantic_sha256", "f" * 64)
    serving.commit()

    cache = facets.facet_cache_for_window(
        serving,
        [chunk],
        "workspace-a",
        SimpleNamespace(facet_sha256="f" * 64),
        reuse_inference_artifacts=True,
    )

    legacy_id = chunk_projection.chunk_id(
        chunk["content"],
        chunk["source_path"],
        chunk["section_path"],
        workspace_id="workspace-a",
    )
    assert cache[legacy_id].classifier_version == "classifier-v1"


def test_facet_cache_keeps_chunk_hits_when_legacy_index_has_no_parent_table(
    tmp_path,
) -> None:
    serving = connections.open_db(tmp_path / "legacy-serving.db")
    chunk_projection.init_schema(serving, embed_dim=3)
    chunk = make_chunk(
        "ordinary canonical body",
        source="lessons",
        source_path="docs/ordinary.md",
        section_path="Ordinary",
        workspace_id="workspace-a",
    )
    project_chunks([chunk], source_name="lessons")
    chunk.update(
        classifier_version="classifier-v1",
        tau_version="tau-v1",
        content_types=["mechanism"],
        facet_posteriors={"mechanism": 0.9},
    )
    chunk_projection.insert_chunk(serving, chunk=chunk, embedding=[0.0] * 3, now_epoch=1)
    metadata.set_meta(serving, "facet_semantic_sha256", "f" * 64)
    serving.execute("DROP TABLE chunk_parents")
    serving.commit()

    cache = facets.facet_cache_for_window(
        serving,
        [chunk],
        "workspace-a",
        SimpleNamespace(facet_sha256="f" * 64),
        reuse_inference_artifacts=True,
    )

    legacy_id = chunk_projection.chunk_id(
        chunk["content"],
        chunk["source_path"],
        chunk["section_path"],
        workspace_id="workspace-a",
    )
    assert cache[legacy_id].classifier_version == "classifier-v1"


def test_unsupported_pre_geometry_format_is_not_reused(tmp_path) -> None:
    serving = connections.open_db(tmp_path / "pre-geometry-serving.db")
    serving.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    serving.execute(
        "CREATE TABLE chunks ("
        "id TEXT PRIMARY KEY, passage_content_hash TEXT, content TEXT, "
        "source_path TEXT, section_path TEXT, workspace_id TEXT, "
        "content_types TEXT, facet_posteriors TEXT, classifier_version TEXT, "
        "tau_version TEXT, memory_id TEXT)"
    )
    content = "canonical body retained across geometry migration"
    incoming = make_chunk(
        content,
        source="lessons",
        source_path="docs/legacy.md",
        section_path="Legacy",
        workspace_id="workspace-a",
    )
    project_chunks([incoming], source_name="lessons")
    passage_hash = incoming["passage_content_hash"]
    serving.execute(
        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
        (
            "pre-geometry-id",
            passage_hash,
            content,
            "docs/legacy.md",
            "Legacy",
            "workspace-a",
            '["mechanism"]',
            '{"mechanism":0.9}',
            "classifier-v1",
            "tau-v1",
        ),
    )
    metadata.set_meta(serving, "facet_semantic_sha256", "f" * 64)
    serving.commit()

    cache = facets.facet_cache_for_window(
        serving,
        [incoming],
        "workspace-a",
        SimpleNamespace(facet_sha256="f" * 64),
        reuse_inference_artifacts=True,
    )

    # Only the current storage contract supplies reusable inference. The
    # current-layout parent/passage tests above protect warm geometry changes.
    assert cache == {}
    serving.close()
