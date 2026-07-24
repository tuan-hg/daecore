from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from daecore import storage
from daecore.retrieval.build import vectors
from daecore.retrieval.build.contract import (
    BuildSemanticContract,
    SourceRevision,
)
from daecore.retrieval.build.state import (
    WalCheckpointCadence,
    initialize_build_state,
    read_stage,
)
from daecore.retrieval.build.vectors import (
    embed_missing_vectors,
    reuse_serving_vectors,
)


def _contract() -> BuildSemanticContract:
    return BuildSemanticContract(
        build_state_version=2,
        index_schema_version=str(storage.SCHEMA_VERSION),
        resolved_config_sha256="0" * 64,
        parser_contract_version=1,
        facet_contract_version=1,
        embedding_contract_version=1,
        projection_contract_version=1,
        parser_artifacts=(),
        embedder_model="model",
        embedder_dim=3,
        embedder_max_seq=16,
        embedder_artifacts=(),
        tokenizer_artifacts=(),
        classifier_version=None,
        classifier_artifacts=(),
        tau_version=None,
        precision="float32-le",
        encrypted_index=False,
    )


def _open_candidate(path: Path):
    conn = storage.open_db(path)
    storage.init_schema(conn, embed_dim=3)
    initialize_build_state(
        conn,
        contract=_contract(),
        source_revision=SourceRevision.from_items([]),
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )
    return conn


def _chunk(content: str) -> dict:
    # The writer accepts only fully projected rows; stamp through the shared
    # projection helper (the same CorpusProjector the indexer uses).
    from tests._helpers.chunks import make_chunk, project_chunks

    chunk = make_chunk(
        content,
        source="docs",
        source_path=f"{content}.md",
        section_path=None,
        workspace_id="ws",
    )
    return project_chunks([chunk], source_name="docs")[0]


class _Embedder:
    def __init__(self, *, fail_call: int | None = None) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.fail_call = fail_call

    def embed(self, texts, *, batch_size, parallel):
        batch = tuple(texts)
        self.calls.append(batch)
        if self.fail_call == len(self.calls):
            raise RuntimeError("injected embed failure")
        for text in batch:
            yield np.asarray([len(text), 2.0, 3.0], dtype=np.float32)


def test_reuse_serving_vectors_copies_packed_blobs_without_decoding(tmp_path: Path) -> None:
    serving = storage.open_db(tmp_path / "serving.db")
    candidate = _open_candidate(tmp_path / "candidate.db")
    try:
        storage.init_schema(serving, embed_dim=3)
        for text in ("same", "new"):
            storage.stage_chunk(candidate, chunk=_chunk(text), now_epoch=1)
        storage.insert_chunk(
            serving,
            chunk=_chunk("same"),
            embedding=[1.0, 2.0, 3.0],
            now_epoch=1,
        )
        serving.commit()
        candidate.commit()

        copied = reuse_serving_vectors(candidate, serving, batch_size=1)

        assert copied.reused == 1
        assert copied.bytes_copied == len(storage.pack_float32([1.0, 2.0, 3.0]))
        row = candidate.execute(
            "SELECT embedding FROM vec_chunks "
            "JOIN chunks ON chunks.rowid = vec_chunks.rowid "
            "WHERE chunks.content = 'same'"
        ).fetchone()
        assert bytes(row[0]) == storage.pack_float32([1.0, 2.0, 3.0])
    finally:
        serving.close()
        candidate.close()


def test_embed_missing_vectors_commits_each_window_and_resumes(tmp_path: Path) -> None:
    candidate = _open_candidate(tmp_path / "candidate.db")
    try:
        for text in ("a", "bb", "ccc", "dddd", "eeeee"):
            storage.stage_chunk(candidate, chunk=_chunk(text), now_epoch=1)
        candidate.commit()

        failing = _Embedder(fail_call=2)
        with pytest.raises(RuntimeError, match="injected embed failure"):
            embed_missing_vectors(candidate, failing, batch_size=2)

        assert candidate.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0] == 2
        assert read_stage(candidate, "embed") is None

        resumed = _Embedder()
        metrics = embed_missing_vectors(candidate, resumed, batch_size=2)

        assert metrics.embedded == 3
        assert candidate.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0] == 5
        assert read_stage(candidate, "embed") is not None
        assert max(len(call) for call in resumed.calls) <= 2
    finally:
        candidate.close()


def test_embed_missing_vectors_pages_the_pending_set(monkeypatch, tmp_path: Path) -> None:
    candidate = _open_candidate(tmp_path / "candidate.db")
    try:
        for index in range(17):
            storage.stage_chunk(candidate, chunk=_chunk(f"item-{index}"), now_epoch=1)
        candidate.commit()
        observed_windows: list[int] = []
        original = vectors._hydrate_vector_window

        def recording_window(conn, ordered_rows):
            window = original(conn, ordered_rows)
            observed_windows.append(len(window))
            return window

        monkeypatch.setattr(vectors, "_hydrate_vector_window", recording_window)

        metrics = embed_missing_vectors(candidate, _Embedder(), batch_size=3)

        assert metrics.embedded == 17
        assert max(observed_windows) <= 3
        assert len(observed_windows) == 6
    finally:
        candidate.close()


def test_embed_missing_vectors_orders_longest_first(tmp_path: Path) -> None:
    candidate = _open_candidate(tmp_path / "candidate.db")
    try:
        for text in ("x", "l" * 40, "medium-length", "z" * 25):
            storage.stage_chunk(candidate, chunk=_chunk(text), now_epoch=1)
        candidate.commit()
        embedder = _Embedder()

        embed_missing_vectors(candidate, embedder, batch_size=2)

        assert [len(text) for text in embedder.calls[0]] == [40, 25]
        assert [len(text) for text in embedder.calls[1]] == [13, 1]
    finally:
        candidate.close()


def test_embed_missing_vectors_honors_ram_governor_batch_sizes(tmp_path: Path) -> None:
    candidate = _open_candidate(tmp_path / "candidate.db")
    try:
        for index in range(5):
            storage.stage_chunk(candidate, chunk=_chunk("x" * (index + 1)), now_epoch=1)
        candidate.commit()
        embedder = _Embedder()

        class _Governor:
            def __init__(self):
                self.calls = 0

            def before_batch(self):
                sizes = (1, 2, 2)
                size = sizes[min(self.calls, len(sizes) - 1)]
                self.calls += 1
                return size

        governor = _Governor()
        embed_missing_vectors(
            candidate,
            embedder,
            batch_size=4,
            governor=governor,
        )

        assert [len(call) for call in embedder.calls] == [1, 2, 2]
        assert governor.calls == 3
    finally:
        candidate.close()


def test_embed_missing_vectors_closes_read_window_before_wal_checkpoint(
    tmp_path: Path,
) -> None:
    candidate = _open_candidate(tmp_path / "candidate.db")
    try:
        for index in range(4):
            storage.stage_chunk(
                candidate,
                chunk=_chunk("x" * (index + 1)),
                now_epoch=1,
            )
        candidate.commit()

        embed_missing_vectors(
            candidate,
            _Embedder(),
            batch_size=1,
            checkpoint_cadence=WalCheckpointCadence(
                interval_seconds=3600.0,
                batch_limit=1,
            ),
        )

        assert candidate.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()[0] == 0
    finally:
        candidate.close()
