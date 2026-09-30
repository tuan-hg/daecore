from __future__ import annotations

import pytest

from daecore import storage
from daecore.retrieval.searcher import embedding_compatibility_evidence
from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta


@pytest.fixture
def current_index(tmp_path):
    conn = storage.open_db(tmp_path / "index.db")
    storage.init_schema(conn)
    storage.set_meta(conn, "embedder_dim", "768")
    storage.set_meta(conn, "embedder_model", "baseline-model")
    stamp_build_contract_meta(conn, character_geometry())
    try:
        yield conn
    finally:
        conn.close()


def _report(conn):
    return storage.check_version_drift(
        conn,
        embed_dim=768,
        embedder_model="baseline-model",
        compatibility=embedding_compatibility_evidence(),
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("geometry_version", None),
        ("chunking_contract_version", "999"),
        ("passage_counter_sha256", "not-a-hash"),
    ],
)
def test_non_current_geometry_metadata_refuses(current_index, key, value):
    if value is None:
        current_index.execute("DELETE FROM daecore_meta WHERE key = ?", (key,))
    else:
        storage.set_meta(current_index, key, value)
    current_index.commit()

    report = _report(current_index)

    assert (report.kind, report.severity) == ("geometry-contract", "fail")
    assert report.refuse
    assert key in report.message
