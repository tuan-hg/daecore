"""Watched-file delta embedding under the execution-profile authority.

Covers the compatibility gate that keeps live inserts out of an
incompatible served generation, the bounded device-yielding batch loop, and
the shared-breaker accounting a resident daemon session feeds.
"""
from __future__ import annotations

import sqlite3

import pytest

from daecore import storage
from daecore.inference.profile import ModelRole, circuit
from daecore.retrieval import indexer


@pytest.fixture(autouse=True)
def _fresh_breaker():
    circuit.reset_all_for_tests()
    yield
    circuit.reset_all_for_tests()


@pytest.fixture()
def meta_conn():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute(
        'CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)'
    )
    yield conn
    conn.close()


class TestDeltaCompatGate:
    @staticmethod
    def _stamp_active(meta_conn):
        from tests._helpers.execution_profile import (
            stamp_active_embedding_execution,
        )

        stamp_active_embedding_execution(meta_conn)

    def test_missing_execution_identity_pauses_live_updates(self, meta_conn):
        fault = indexer._embed_compat_mismatch(meta_conn)
        assert fault is not None
        assert 'complete embedding execution identity' in fault

    def test_matching_contract_admits_inserts(self, meta_conn):
        self._stamp_active(meta_conn)
        assert indexer._embed_compat_mismatch(meta_conn) is None

    def test_changed_contract_pauses_live_updates(self, meta_conn):
        storage.set_meta(meta_conn, 'embed_compat_contract', 'future.embed.v9')
        fault = indexer._embed_compat_mismatch(meta_conn)
        assert fault is not None
        assert 'refresh --all' in fault

    def test_unapproved_active_corpus_realization_is_refused(
        self, meta_conn, monkeypatch,
    ):
        # Same recorded contract, but the active profile's corpus realization
        # is not among its approved members — the gate must refuse rather
        # than trust the shared model name.
        import dataclasses

        from daecore.inference.profile import active_profile
        from daecore.inference.profile.state import ActiveProfile

        baseline = active_profile()
        self._stamp_active(meta_conn)
        rogue_placements = tuple(
            dataclasses.replace(
                entry,
                provider='CUDAExecutionProvider',
                provider_chain=('CUDAExecutionProvider',),
                realization='int4-cuda',
            )
            if entry.role is ModelRole.CORPUS_EMBEDDING
            else entry
            for entry in baseline.profile.placements
        )
        rogue_profile = dataclasses.replace(
            baseline.profile, placements=rogue_placements,
        )
        monkeypatch.setattr(
            'daecore.inference.profile.active_profile',
            lambda home=None: ActiveProfile(
                profile=rogue_profile,
                provenance='record',
                record=baseline.record,
                detail=None,
            ),
        )
        fault = indexer._embed_compat_mismatch(meta_conn)
        assert fault is not None
        assert 'int4-cuda' in fault


class _RecordingEmbedder:
    def __init__(self):
        self.batches: list[int] = []

    def embed(self, texts, *, batch_size, parallel):
        assert parallel is None
        self.batches.append(len(list(texts)))
        return [[0.0, 1.0] for _ in texts]


class TestBoundedDeltaBatches:
    def test_resident_session_embeds_in_bounded_batches(self, monkeypatch):
        monkeypatch.setattr(indexer, 'EMBED_BATCH_SIZE', 4)
        embedder = _RecordingEmbedder()
        out = indexer._embed_delta_texts(
            [f'chunk {i}' for i in range(10)],
            document_embedder=embedder,
            model_id='release/embedder',
        )
        assert embedder.batches == [4, 4, 2]
        assert len(out) == 10

    def test_serialized_provider_takes_the_device_lock_per_batch(
        self, monkeypatch,
    ):
        from daecore.inference import _locked_session

        monkeypatch.setattr(indexer, 'EMBED_BATCH_SIZE', 3)
        monkeypatch.setattr(
            indexer, '_embedder_providers',
            lambda: ['DmlExecutionProvider', 'CPUExecutionProvider'],
        )
        acquisitions = []

        class _CountingLock:
            def __enter__(self):
                acquisitions.append('enter')

            def __exit__(self, *exc):
                acquisitions.append('exit')
                return False

        monkeypatch.setattr(
            _locked_session, '_NONCONCURRENT_RUN_LOCK', _CountingLock(),
        )
        indexer._embed_delta_texts(
            [f'chunk {i}' for i in range(7)],
            document_embedder=_RecordingEmbedder(),
            model_id='release/embedder',
        )
        # Three bounded batches, each acquiring AND releasing the device lock
        # so interactive reranking interleaves between them.
        assert acquisitions == ['enter', 'exit'] * 3

    def test_concurrent_safe_providers_never_touch_the_device_lock(
        self, monkeypatch,
    ):
        import contextlib

        from daecore.inference._locked_session import device_serialization

        assert isinstance(
            device_serialization(['CPUExecutionProvider']),
            contextlib.nullcontext,
        )
        assert isinstance(
            device_serialization(
                ['CUDAExecutionProvider', 'CPUExecutionProvider'],
            ),
            contextlib.nullcontext,
        )
        assert not isinstance(
            device_serialization(
                ['DmlExecutionProvider', 'CPUExecutionProvider'],
            ),
            contextlib.nullcontext,
        )

    def test_empty_texts_never_touch_a_session_or_the_breaker(
        self, monkeypatch,
    ):
        # Deletions, renames, and unchanged-content events embed nothing:
        # they must not resolve (or cold-construct) any session.
        monkeypatch.setattr(
            indexer, 'make_embedder',
            lambda **_kw: pytest.fail('no session may be built for zero texts'),
        )
        out = indexer._embed_delta_texts(
            [], document_embedder=None, model_id='release/embedder',
        )
        assert out == []
        assert circuit.snapshot_all() == {}

    def test_residency_refusal_passes_through_without_recounting(
        self, monkeypatch,
    ):
        # The resident owner already fed the breaker (refusal or recorded
        # construction failure); recounting here would let cooldown
        # deferrals masquerade as fresh consecutive failures and latch a
        # role without five real faults.
        class _Refusing:
            def embed(self, *_a, **_k):
                raise circuit.ResidencyRefused('corpus embedding is cooling')

        with pytest.raises(circuit.ResidencyRefused):
            indexer._embed_delta_texts(
                ['chunk'],
                document_embedder=_Refusing(),
                model_id='release/embedder',
            )
        assert circuit.snapshot(ModelRole.CORPUS_EMBEDDING).consecutive_failures == 0

    def test_resident_failure_and_success_feed_the_shared_breaker(
        self, monkeypatch,
    ):
        monkeypatch.setattr(indexer, 'EMBED_BATCH_SIZE', 4)

        class _Exploding:
            def embed(self, *_a, **_k):
                raise RuntimeError('device removed')

        with pytest.raises(RuntimeError, match='device removed'):
            indexer._embed_delta_texts(
                ['chunk'],
                document_embedder=_Exploding(),
                model_id='release/embedder',
            )
        snapshot = circuit.snapshot(ModelRole.CORPUS_EMBEDDING)
        assert snapshot.consecutive_failures == 1
        indexer._embed_delta_texts(
            ['chunk'],
            document_embedder=_RecordingEmbedder(),
            model_id='release/embedder',
        )
        assert circuit.snapshot(ModelRole.CORPUS_EMBEDDING).state == 'closed'
        assert circuit.snapshot_all() == {}


class TestResidentDeltaEmbedder:
    def test_daemon_reuses_one_session_until_the_placement_changes(
        self, monkeypatch,
    ):
        from daecore.server import _state, lifecycle

        constructed = []
        monkeypatch.setattr(_state, '_delta_embedder', None)
        monkeypatch.setattr(_state, '_delta_embedder_key', None)
        monkeypatch.setattr(
            lifecycle, '_get_config',
            lambda: type('C', (), {'embedder_model': 'release/embedder'})(),
        )
        monkeypatch.setattr(
            lifecycle, 'make_embedder',
            lambda **kw: constructed.append(kw) or object(),
        )
        first = lifecycle._resident_delta_embedder()
        second = lifecycle._resident_delta_embedder()
        assert first is second
        assert len(constructed) == 1

    def test_suspended_corpus_role_refuses_and_drops_the_session(
        self, monkeypatch,
    ):
        from daecore.server import _state, lifecycle

        monkeypatch.setattr(_state, '_delta_embedder', object())
        monkeypatch.setattr(_state, '_delta_embedder_key', ('stale',))
        for index in range(circuit.LATCH_AFTER_CONSECUTIVE_FAILURES):
            circuit.note_failure(ModelRole.CORPUS_EMBEDDING, f'boom {index}')
        with pytest.raises(RuntimeError, match='deferring live updates'):
            lifecycle._resident_delta_embedder()
        assert _state._delta_embedder is None

    def test_construction_failure_counts_against_the_breaker(
        self, monkeypatch,
    ):
        from daecore.server import _state, lifecycle

        monkeypatch.setattr(_state, '_delta_embedder', None)
        monkeypatch.setattr(_state, '_delta_embedder_key', None)
        monkeypatch.setattr(
            lifecycle, '_get_config',
            lambda: type('C', (), {'embedder_model': 'release/embedder'})(),
        )

        def _boom(**_kw):
            raise RuntimeError('no provider')

        monkeypatch.setattr(lifecycle, 'make_embedder', _boom)
        # ResidencyRefused = "already accounted": the embed path must not
        # count this a second time.
        with pytest.raises(circuit.ResidencyRefused, match='no provider'):
            lifecycle._resident_delta_embedder()
        assert (
            circuit.snapshot(ModelRole.CORPUS_EMBEDDING).consecutive_failures
            == 1
        )

    def test_lazy_handle_resolves_the_session_only_on_embed(
        self, monkeypatch,
    ):
        from daecore.server import lifecycle

        resolutions: list[list[str]] = []

        class _Session:
            def embed(self, texts, **_kw):
                return [[0.0] for _ in texts]

        def _resolve():
            resolutions.append(['resolved'])
            return _Session()

        monkeypatch.setattr(lifecycle, '_resident_delta_embedder', _resolve)
        handle = lifecycle.ResidentDeltaEmbedderHandle()
        assert resolutions == []
        out = handle.embed(['a', 'b'], batch_size=2, parallel=None)
        assert len(out) == 2
        assert len(resolutions) == 1
