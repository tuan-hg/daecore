from __future__ import annotations

import pytest

from daecore.retrieval.searcher import embedding_compatibility_evidence
from daecore.storage.index import chunk_projection, connections, metadata, profiles
from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta


@pytest.fixture
def current_index(tmp_path):
    conn = connections.open_db(tmp_path / "index.db")
    chunk_projection.init_schema(conn)
    metadata.set_meta(conn, "embedder_dim", "768")
    metadata.set_meta(conn, "embedder_model", "baseline-model")
    stamp_build_contract_meta(conn, character_geometry())
    try:
        yield conn
    finally:
        conn.close()


def _report(conn):
    return profiles.check_version_drift(
        conn,
        embed_dim=768,
        embedder_model="baseline-model",
        compatibility=embedding_compatibility_evidence(),
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("geometry_version", None),
        ("chunking_contract_version", "2"),  # Indexed by the prefix-search cutter.
        ("chunking_contract_version", "999"),
        ("passage_counter_sha256", "not-a-hash"),
    ],
)
def test_non_current_geometry_metadata_refuses(current_index, key, value):
    if value is None:
        current_index.execute("DELETE FROM daecore_meta WHERE key = ?", (key,))
    else:
        metadata.set_meta(current_index, key, value)
    current_index.commit()

    report = _report(current_index)

    assert report.kind == "geometry-contract"
    assert not report.is_ok
    assert key in report.message


@pytest.mark.parametrize('rule', [None, 'another rule'])
def test_an_index_whose_keywords_another_rule_split_cannot_serve(current_index, rule):
    metadata.delete_meta(current_index, 'word_rule')
    if rule is not None:
        metadata.set_meta(current_index, 'word_rule', rule)
    current_index.commit()

    report = _report(current_index)

    assert report.kind == 'word-rule' and not report.is_ok
    assert 'daecore refresh --all' in report.message
