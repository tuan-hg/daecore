from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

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
    BuildCancelled,
    embed_missing_vectors,
    reuse_serving_vectors,
)
from daecore.storage.index import chunk_projection, connections, vector_encoding
from tests._helpers.build_contract import make_build_semantic_contract


def _contract() -> BuildSemanticContract:
    return make_build_semantic_contract()


def _open_candidate(path: Path):
    conn = connections.open_db(path)
    chunk_projection.init_schema(conn, embed_dim=3)
    initialize_build_state(
        conn,
        contract=_contract(),
        source_revision=SourceRevision.from_items([]),
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )
    return conn


def _chunk(content: str, *, path: str | None = None) -> dict:
    # The writer accepts only fully projected rows; stamp through the shared
    # projection helper (the same CorpusProjector the indexer uses).
    from tests._helpers.chunks import make_chunk, project_chunks

    chunk = make_chunk(
        content,
        source="docs",
        source_path=path or f"{content}.md",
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


def test_copied_occurrences_are_embedded_once_and_all_membership_is_sealed(tmp_path):
    from tests._helpers.chunks import make_chunk, project_chunks

    candidate = _open_candidate(tmp_path / 'candidate.db')
    try:
        for number in range(80):
            chunk = project_chunks([make_chunk(
                'same exact passage', source='docs', source_path=f'{number}.md',
                workspace_id='ws',
            )], source_name='docs')[0]
            chunk_projection.stage_chunk(candidate, chunk=chunk, now_epoch=1)
        candidate.commit()
        embedder = _Embedder()
        metrics = embed_missing_vectors(candidate, embedder, batch_size=7)
        assert metrics.embedded == 1
        assert embedder.calls == [('same exact passage',)]
        assert candidate.execute('SELECT count(*) FROM vec_chunks').fetchone()[0] == 1
        assert candidate.execute('SELECT count(*) FROM chunk_vectors').fetchone()[0] == 80
        # A resumed stage verifies every canonical member through its shared vector.
        assert embed_missing_vectors(candidate, embedder, batch_size=7).embedded == 0
        assert len(embedder.calls) == 1
    finally:
        candidate.close()


def test_warm_reuse_counts_shared_vectors_and_physical_bytes(tmp_path):
    from tests._helpers.chunks import make_chunk, project_chunks

    serving = connections.open_db(tmp_path / 'serving.db')
    candidate = _open_candidate(tmp_path / 'candidate.db')
    try:
        chunk_projection.init_schema(serving, embed_dim=3)
        for number in range(80):
            chunk = project_chunks([make_chunk(
                'one repeated passage', source='docs', source_path=f'{number}.md',
                workspace_id='ws',
            )], source_name='docs')[0]
            chunk_projection.insert_chunk(serving, chunk=chunk, embedding=[1.0, 2.0, 3.0], now_epoch=1)
            chunk_projection.stage_chunk(candidate, chunk=chunk, now_epoch=1)
        serving.commit()
        candidate.commit()

        result = reuse_serving_vectors(candidate, serving, batch_size=7)
        assert result.reused == 1
        assert result.bytes_reused == 7
        assert candidate.execute('SELECT count(*) FROM vec_chunks').fetchone()[0] == 1
        assert candidate.execute('SELECT count(*) FROM chunk_vectors').fetchone()[0] == 80
        assert reuse_serving_vectors(candidate, serving).reused == 0
    finally:
        serving.close()
        candidate.close()


def test_reuse_serving_vectors_copies_packed_blobs_without_decoding(tmp_path: Path) -> None:
    serving = connections.open_db(tmp_path / "serving.db")
    candidate = _open_candidate(tmp_path / "candidate.db")
    try:
        chunk_projection.init_schema(serving, embed_dim=3)
        for text in ("same", "new"):
            chunk_projection.stage_chunk(candidate, chunk=_chunk(text), now_epoch=1)
        chunk_projection.insert_chunk(
            serving,
            chunk=_chunk("same"),
            embedding=[1.0, 2.0, 3.0],
            now_epoch=1,
        )
        serving.commit()
        candidate.commit()

        copied = reuse_serving_vectors(candidate, serving, batch_size=1)

        assert copied.reused == 1
        assert copied.bytes_reused == len(vector_encoding.pack_embedding([1.0, 2.0, 3.0]))
        row = candidate.execute(
            "SELECT embedding_ref FROM chunk_vectors "
            "JOIN chunks ON chunks.rowid = chunk_vectors.rowid "
            "WHERE chunks.content_ref = ?", (candidate.payloads.stage(b'same').hex(),),
        ).fetchone()
        assert candidate.payloads.read([row[0]]) == [vector_encoding.pack_embedding([1.0, 2.0, 3.0])]
    finally:
        serving.close()
        candidate.close()


def test_reuse_serving_vectors_matches_byte_identical_content_after_id_change(
    tmp_path: Path,
) -> None:
    serving = connections.open_db(tmp_path / "serving.db")
    candidate = _open_candidate(tmp_path / "candidate.db")
    try:
        chunk_projection.init_schema(serving, embed_dim=3)
        old = _chunk("stable bytes")
        from tests._helpers.chunks import make_chunk, project_chunks

        new = project_chunks(
            [
                make_chunk(
                    "stable bytes",
                    source="docs",
                    source_path="moved.md",
                    section_path=None,
                    workspace_id="ws",
                )
            ],
            source_name="docs",
        )[0]
        chunk_projection.stage_chunk(candidate, chunk=new, now_epoch=2)
        chunk_projection.insert_chunk(
            serving,
            chunk=old,
            embedding=[1.0, 2.0, 3.0],
            now_epoch=1,
        )
        serving.commit()
        candidate.commit()
        assert candidate.execute("SELECT id FROM chunks").fetchone()[0] != (
            serving.execute("SELECT id FROM chunks").fetchone()[0]
        )

        copied = reuse_serving_vectors(candidate, serving, batch_size=1)

        assert copied.reused == 1
        assert candidate.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0] == 1
    finally:
        serving.close()
        candidate.close()


def test_content_reuse_never_writes_through_serving_connection(
    tmp_path: Path,
) -> None:
    serving = connections.open_db(tmp_path / "serving.db")
    candidate = _open_candidate(tmp_path / "candidate.db")

    try:
        chunk_projection.init_schema(serving, embed_dim=3)
        chunk_projection.stage_chunk(
            candidate,
            chunk=_chunk("same bytes at a new identity"),
            now_epoch=2,
        )
        from tests._helpers.chunks import make_chunk, project_chunks

        old = project_chunks(
            [
                make_chunk(
                    "same bytes at a new identity",
                    source="docs",
                    source_path="old-location.md",
                    section_path=None,
                    workspace_id="ws",
                )
            ],
            source_name="docs",
        )[0]
        chunk_projection.insert_chunk(
            serving,
            chunk=old,
            embedding=[1.0, 2.0, 3.0],
            now_epoch=1,
        )
        serving.commit()
        candidate.commit()

        reader = connections.open_db_readonly(tmp_path / 'serving.db', allow_wal=True)
        try:
            copied = reuse_serving_vectors(candidate, reader, batch_size=1)
        finally:
            reader.close()

        assert copied.reused == 1
    finally:
        serving.close()
        candidate.close()


def test_current_reuse_does_not_scan_the_serving_population(tmp_path):
    serving = connections.open_db(tmp_path / 'serving.db')
    candidate = _open_candidate(tmp_path / 'candidate.db')
    try:
        chunk_projection.init_schema(serving, embed_dim=3)
        for number in range(2048):
            chunk_projection.insert_chunk(serving, chunk=_chunk(f'text {number}'),
                                 embedding=[1.0, 2.0, 3.0], now_epoch=1)
        chunk_projection.stage_chunk(candidate, chunk=_chunk('text 1000', path='renamed.md'), now_epoch=1)
        serving.commit()
        candidate.commit()
        steps = 0

        def progress():
            nonlocal steps
            steps += 100
            return 0

        serving.set_progress_handler(progress, 100)
        result = reuse_serving_vectors(candidate, serving, batch_size=1)
        serving.set_progress_handler(None, 0)
        assert result.reused == 1
        # Count native work, not wall time: a count/hash scan across the
        # serving population must not return to a one-text rename.
        assert steps < 2000
    finally:
        serving.close()
        candidate.close()


def test_current_reuse_resumes_after_a_committed_batch(tmp_path):
    serving = connections.open_db(tmp_path / 'serving.db')
    candidate = _open_candidate(tmp_path / 'candidate.db')
    try:
        chunk_projection.init_schema(serving, embed_dim=3)
        for text in ('one', 'two', 'three'):
            chunk_projection.insert_chunk(serving, chunk=_chunk(text), embedding=[1.0, 2.0, 3.0], now_epoch=1)
            chunk_projection.stage_chunk(candidate, chunk=_chunk(text, path=f'moved/{text}.md'), now_epoch=1)
        serving.commit()
        candidate.commit()

        class Interrupt:
            def after_batch(self, connection):
                assert not connection.in_transaction
                raise RuntimeError('interrupted after vector commit')

        with pytest.raises(RuntimeError, match='interrupted after vector commit'):
            reuse_serving_vectors(candidate, serving, batch_size=1, checkpoint_cadence=Interrupt())
        assert candidate.execute('SELECT count(*) FROM vec_chunks').fetchone()[0] == 1
        assert reuse_serving_vectors(candidate, serving, batch_size=1).reused == 2
        assert candidate.execute('SELECT count(*) FROM vec_chunks').fetchone()[0] == 3
        assert reuse_serving_vectors(candidate, serving, batch_size=1).reused == 0
    finally:
        serving.close()
        candidate.close()


def test_embed_missing_vectors_commits_each_window_and_resumes(tmp_path: Path) -> None:
    candidate = _open_candidate(tmp_path / "candidate.db")
    try:
        for text in ("a", "bb", "ccc", "dddd", "eeeee"):
            chunk_projection.stage_chunk(candidate, chunk=_chunk(text), now_epoch=1)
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


def test_embed_missing_vectors_reports_only_durable_progress(tmp_path: Path) -> None:
    candidate = _open_candidate(tmp_path / "candidate.db")
    try:
        for text in ("a", "bb", "ccc", "dddd", "eeeee"):
            chunk_projection.stage_chunk(candidate, chunk=_chunk(text), now_epoch=1)
        candidate.commit()
        progress = []

        metrics = embed_missing_vectors(
            candidate,
            _Embedder(),
            batch_size=2,
            on_progress=lambda done, total, lengths: progress.append((done, total, lengths)),
        )

        assert metrics.embedded == 5
        assert progress == [(0, 5, ()), (2, 5, (5, 4)), (4, 5, (3, 2)), (5, 5, (1,))]
    finally:
        candidate.close()


def test_embed_cancellation_stops_after_committed_batch_and_remains_resumable(
    tmp_path: Path,
) -> None:
    candidate = _open_candidate(tmp_path / "candidate.db")
    try:
        for text in ("a", "bb", "ccc", "dddd"):
            chunk_projection.stage_chunk(candidate, chunk=_chunk(text), now_epoch=1)
        candidate.commit()
        cancelled = False

        def _progress(done: int, _total: int, _lengths) -> None:
            nonlocal cancelled
            cancelled = done >= 2

        with pytest.raises(BuildCancelled, match="cancelled"):
            embed_missing_vectors(
                candidate,
                _Embedder(),
                batch_size=2,
                on_progress=_progress,
                cancel_requested=lambda: cancelled,
            )

        assert candidate.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0] == 2
        assert read_stage(candidate, "embed") is None

        resumed = embed_missing_vectors(candidate, _Embedder(), batch_size=2)
        assert resumed.embedded == 2
        assert read_stage(candidate, "embed") is not None
    finally:
        candidate.close()


def test_embed_missing_vectors_pages_the_pending_set(monkeypatch, tmp_path: Path) -> None:
    candidate = _open_candidate(tmp_path / "candidate.db")
    try:
        for index in range(17):
            chunk_projection.stage_chunk(candidate, chunk=_chunk(f"item-{index}"), now_epoch=1)
        candidate.commit()
        observed_windows: list[int] = []
        from daecore.storage.index import payloads

        original = payloads.read_texts

        def recording_window(conn, references):
            references = list(references)
            observed_windows.append(len(references))
            return original(conn, references)

        monkeypatch.setattr(payloads, "read_texts", recording_window)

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
            chunk_projection.stage_chunk(candidate, chunk=_chunk(text), now_epoch=1)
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
            chunk_projection.stage_chunk(candidate, chunk=_chunk("x" * (index + 1)), now_epoch=1)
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
            chunk_projection.stage_chunk(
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
