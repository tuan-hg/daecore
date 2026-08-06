from __future__ import annotations

from types import SimpleNamespace

from daecore import storage
from daecore.retrieval.build import pipeline
from tests._helpers.chunk_geometry import character_geometry
from tests._helpers.chunks import make_chunk, project_chunks


def test_facet_cache_reuses_retained_overflow_parent(tmp_path) -> None:
    serving = storage.open_db(tmp_path / "serving.db")
    storage.init_schema(serving, embed_dim=3)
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
    storage.stage_chunk_parent(serving, chunk=parent, now_epoch=1)
    storage.set_meta(serving, "facet_semantic_sha256", "f" * 64)
    serving.commit()

    cache = pipeline._facet_cache_for_window(
        None,
        serving,
        [chunk],
        "workspace-a",
        SimpleNamespace(facet_sha256="f" * 64),
        reuse_inference_artifacts=True,
    )

    legacy_id = storage.chunk_id(
        chunk["content"],
        chunk["source_path"],
        chunk["section_path"],
        workspace_id="workspace-a",
    )
    assert cache[legacy_id].classifier_version == "classifier-v1"


def test_facet_cache_keeps_chunk_hits_when_legacy_index_has_no_parent_table(
    tmp_path,
) -> None:
    serving = storage.open_db(tmp_path / "legacy-serving.db")
    storage.init_schema(serving, embed_dim=3)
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
    storage.insert_chunk(serving, chunk=chunk, embedding=[0.0] * 3, now_epoch=1)
    storage.set_meta(serving, "facet_semantic_sha256", "f" * 64)
    serving.execute("DROP TABLE chunk_parents")
    serving.commit()

    cache = pipeline._facet_cache_for_window(
        None,
        serving,
        [chunk],
        "workspace-a",
        SimpleNamespace(facet_sha256="f" * 64),
        reuse_inference_artifacts=True,
    )

    legacy_id = storage.chunk_id(
        chunk["content"],
        chunk["source_path"],
        chunk["section_path"],
        workspace_id="workspace-a",
    )
    assert cache[legacy_id].classifier_version == "classifier-v1"
