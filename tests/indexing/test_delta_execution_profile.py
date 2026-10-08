"""Watched-file delta embedding under the execution-profile authority.

Covers the compatibility gate that keeps live inserts out of an
incompatible served generation, the bounded device-yielding batch loop, and
the shared-breaker accounting a resident daemon session feeds.
"""
from __future__ import annotations

import sqlite3

import pytest

from daecore.inference import profile as execution_profile
from daecore.inference.profile import ModelRole
from daecore.retrieval import delta, embedders
from daecore.storage.index import metadata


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
        fault = execution_profile.embed_compat_mismatch(meta_conn)
        assert fault is not None
        assert 'complete embedding execution identity' in fault

    def test_matching_contract_admits_inserts(self, meta_conn):
        self._stamp_active(meta_conn)
        assert execution_profile.embed_compat_mismatch(meta_conn) is None

    def test_changed_contract_pauses_live_updates(self, meta_conn):
        metadata.set_meta(meta_conn, 'embed_compat_contract', 'future.embed.v9')
        fault = execution_profile.embed_compat_mismatch(meta_conn)
        assert fault is not None
        assert 'refresh --all' in fault

    def test_unapproved_active_corpus_realization_is_refused(
        self, meta_conn, monkeypatch,
    ):
        # Same recorded contract, but the active profile's corpus realization
        # is not among its approved members — the gate must refuse rather
        # than trust the shared model name.
        import dataclasses

        from daecore.inference.profile import ActiveProfile, active_profile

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
        fault = execution_profile.embed_compat_mismatch(meta_conn)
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
        monkeypatch.setattr(embedders, 'EMBED_BATCH_SIZE', 4)
        embedder = _RecordingEmbedder()
        out = delta._embed_delta_texts(
            [f'chunk {i}' for i in range(10)],
            document_embedder=embedder,
            model_id='release/embedder',
        )
        assert embedder.batches == [4, 4, 2]
        assert len(out) == 10

    def test_empty_texts_never_touch_a_session_or_the_breaker(
        self, monkeypatch,
    ):
        # Deletions, renames, and unchanged-content events embed nothing:
        # they must not resolve (or cold-construct) any session.
        monkeypatch.setattr(
            embedders, 'make_embedder',
            lambda **_kw: pytest.fail('no session may be built for zero texts'),
        )
        out = delta._embed_delta_texts(
            [], document_embedder=None, model_id='release/embedder',
        )
        assert out == []
        assert execution_profile.breaker_snapshots() == {}

    def test_residency_refusal_passes_through_without_recounting(
        self, monkeypatch,
    ):
        # The resident owner already fed the breaker (refusal or recorded
        # construction failure); recounting here would let cooldown
        # deferrals masquerade as fresh consecutive failures and latch a
        # role without five real faults.
        class _Refusing:
            def embed(self, *_a, **_k):
                raise execution_profile.ResidencyRefused('corpus embedding is cooling')

        with pytest.raises(execution_profile.ResidencyRefused):
            delta._embed_delta_texts(
                ['chunk'],
                document_embedder=_Refusing(),
                model_id='release/embedder',
            )
        assert execution_profile.breaker_snapshot(ModelRole.CORPUS_EMBEDDING).consecutive_failures == 0

    def test_resident_failure_and_success_feed_the_shared_breaker(
        self, monkeypatch,
    ):
        monkeypatch.setattr(embedders, 'EMBED_BATCH_SIZE', 4)

        class _Exploding:
            def embed(self, *_a, **_k):
                raise RuntimeError('device removed')

        with pytest.raises(RuntimeError, match='device removed'):
            delta._embed_delta_texts(
                ['chunk'],
                document_embedder=_Exploding(),
                model_id='release/embedder',
            )
        snapshot = execution_profile.breaker_snapshot(ModelRole.CORPUS_EMBEDDING)
        assert snapshot.consecutive_failures == 1
        delta._embed_delta_texts(
            ['chunk'],
            document_embedder=_RecordingEmbedder(),
            model_id='release/embedder',
        )
        assert execution_profile.breaker_snapshot(ModelRole.CORPUS_EMBEDDING).state == 'closed'
        assert execution_profile.breaker_snapshots() == {}


class TestResidentDeltaEmbedder:
    def test_daemon_reuses_one_session_until_the_placement_changes(
        self, monkeypatch, tmp_path,
    ):
        from daecore.inference import profile, providers
        from daecore.server import lifecycle, model_residency
        from tests._helpers.serving_index import config_for_index

        constructed = []
        active = [profile.profile_for_mode('cpu')]
        monkeypatch.setattr(profile, 'placement', lambda role: active[0].placement(role))
        monkeypatch.setattr(providers, 'placement', lambda role: active[0].placement(role))
        monkeypatch.setattr(
            model_residency, 'make_embedder',
            lambda **kw: constructed.append(kw) or _RecordingEmbedder(),
        )
        with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
            handle = serving.delta_embedder
            assert handle.embed(['a'], batch_size=1, parallel=None) == [[0.0, 1.0]]
            assert handle.embed(['b'], batch_size=1, parallel=None) == [[0.0, 1.0]]
            assert len(constructed) == 1
            active[0] = profile.profile_for_mode('cuda')
            assert handle.embed(['c'], batch_size=1, parallel=None) == [[0.0, 1.0]]
            assert len(constructed) == 2
            assert constructed[0]['providers'] != constructed[1]['providers']

    def test_suspended_corpus_role_refuses_and_drops_the_session(
        self, monkeypatch, tmp_path,
    ):
        import weakref

        from daecore.server import lifecycle, model_residency
        from tests._helpers.serving_index import config_for_index

        sessions = []

        def construct(**_kw):
            model = _RecordingEmbedder()
            sessions.append(weakref.ref(model))
            return model

        monkeypatch.setattr(model_residency, 'make_embedder', construct)
        with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
            serving.delta_embedder.embed(['a'], batch_size=1, parallel=None)
            assert sessions[0]() is not None
            for index in range(execution_profile.LATCH_AFTER_CONSECUTIVE_FAILURES):
                execution_profile.note_failure(ModelRole.CORPUS_EMBEDDING, f'boom {index}')
            with pytest.raises(RuntimeError, match='deferring live updates'):
                serving.delta_embedder.embed(['b'], batch_size=1, parallel=None)
            assert sessions[0]() is None
            execution_profile.note_success(ModelRole.CORPUS_EMBEDDING)
            serving.delta_embedder.embed(['c'], batch_size=1, parallel=None)
            assert len(sessions) == 2

    def test_construction_failure_counts_against_the_breaker(
        self, monkeypatch, tmp_path,
    ):
        from daecore.server import lifecycle, model_residency
        from tests._helpers.serving_index import config_for_index

        def _boom(**_kw):
            raise RuntimeError('no provider')

        monkeypatch.setattr(model_residency, 'make_embedder', _boom)
        # ResidencyRefused = "already accounted": the embed path must not
        # count this a second time.
        with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
            with pytest.raises(execution_profile.ResidencyRefused, match='no provider'):
                delta._embed_delta_texts(
                    ['a'], document_embedder=serving.delta_embedder,
                    model_id=serving.config().embedder_model,
                )
        assert (
            execution_profile.breaker_snapshot(ModelRole.CORPUS_EMBEDDING).consecutive_failures
            == 1
        )

    def test_lazy_handle_resolves_the_session_only_on_embed(
        self, monkeypatch, tmp_path,
    ):
        from daecore.server import lifecycle, model_residency
        from tests._helpers.serving_index import config_for_index

        resolutions: list[list[str]] = []

        class _Session:
            def embed(self, texts, **_kw):
                return [[0.0] for _ in texts]

        def _resolve(**_kw):
            resolutions.append(['resolved'])
            return _Session()

        monkeypatch.setattr(model_residency, 'make_embedder', _resolve)
        with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
            handle = serving.delta_embedder
            assert resolutions == []
            out = handle.embed(['a', 'b'], batch_size=2, parallel=None)
            assert len(out) == 2
            assert len(resolutions) == 1
