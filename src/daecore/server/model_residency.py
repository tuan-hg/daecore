"""Query, memory projection and corpus views owned by one serving lifetime."""

from __future__ import annotations

import threading
from collections.abc import Callable

from daecore import exception_text
from daecore.config import Config
from daecore.inference.providers import query_path_providers
from daecore.retrieval.embedders import make_embedder


class ModelResidency:
    """Build, share, publish and retire independently scheduled embedding views.

    The query model and the corpus view for watched-file deltas are separate
    views that share one physical encoder when their role keys match. The
    serving context owns both locks: construction takes its model build lock,
    publication its singleton lock.
    """

    def __init__(
        self, *, config: Callable[[], Config], ensure_open: Callable[[], None],
        model_build_lock: threading.Lock, singleton_lock: threading.RLock,
        keep_failed_close: Callable[[object], None],
    ) -> None:
        self.config = config
        self._ensure_open = ensure_open
        self._model_build_lock = model_build_lock
        self._singleton_lock = singleton_lock
        self._keep_failed_close = keep_failed_close
        self._model = None
        self._model_key: tuple | None = None
        self._projection_model = None
        self._projection_key: tuple | None = None
        self._model_primed = False
        self._delta_embedder = None
        self._delta_embedder_key: tuple | None = None

    def serving_view(self):
        """The query view that serves now, or None, and whether it has completed an inference.

        Observed without constructing anything or waiting for a lock, so
        readiness and health stay responsive while a model is built.
        """
        return self._model, self._model_primed

    def run_query(self, unit, *, wait: bool = False, served_only: bool = False):
        """Run one query unit on the serving query view and return its result.

        ``unit`` receives the view and does all of its inference before it
        publishes anything. The view is built when missing, ``wait`` letting
        warm-up wait for model staging; ``served_only`` builds nothing and
        refuses a view that has not completed an inference yet.
        """
        if served_only:
            view, served = self.serving_view()
            if view is None or not served:
                raise RuntimeError('the query model has not served yet')
        else:
            view = self.query_model(wait=wait)
        return unit(view)

    def _sharing_peer(self, key):
        for model, model_key in (
            (self._model, self._model_key),
            (self._projection_model, self._projection_key),
            (self._delta_embedder, self._delta_embedder_key),
        ):
            if model is not None and model_key == key:
                return model
        return None

    def query_model(self, *, wait: bool = False, projection: bool = False):
        """One query-provider view per foreground or background projection lane."""
        attribute = '_projection_model' if projection else '_model'
        # Warm path must be genuinely local. Model staging may consult the Hugging
        # Face cache/network, so doing it before this singleton check turns every
        # query into a potential I/O operation even when the model is already live.
        with self._singleton_lock:
            self._ensure_open()
            if (cached := getattr(self, attribute)) is not None:
                return cached

        cfg = self.config()
        # Resolve the registered bundle OUTSIDE every lock read by requests.
        # Foreground callers refuse contention promptly. Background warmup uses
        # the existing bounded wait for staging and cache ownership.
        # Missing bytes, invalid registration, and ownership failures must reach
        # the caller unchanged. Retrying through construction could hide the
        # first error or wait behind preparation that already refused this call.
        from daecore.inference.model.registry import register_embed_model

        register_embed_model(cfg.embedder_model, wait=wait)
        # Construction takes the dedicated build lock, NEVER the singleton lock:
        # `make_embedder` re-enters staging (and waits there), so holding
        # `_singleton_lock` across it would stall every reader of that lock —
        # the warm-admission gate and the daemon's readiness path included —
        # for the length of a cold download. Double-checked publish, so a
        # thread that waited out a sibling's construction reuses its result.
        from daecore.inference.execution import request_lock

        providers = query_path_providers()
        from daecore.inference.profile import ModelRole, placement

        key = (cfg.embedder_model, placement(ModelRole.QUERY_EMBEDDING).realization, tuple(providers))
        with request_lock(self._model_build_lock, provider=providers[0], availability_wait=False):
            with self._singleton_lock:
                if (cached := getattr(self, attribute)) is not None:
                    return cached
            # The query-time embedder must use the same authority-resolved model
            # as the indexer; otherwise queries vectorize with bge-base
            # while the index was built with a LoRA (or vice-versa) and recall
            # collapses.
            peer = self._sharing_peer(key)
            model = make_embedder(
                providers=providers,
                model_id=cfg.embedder_model,
                role=ModelRole.QUERY_EMBEDDING,
                **({'share_with': peer} if peer is not None else {}),
            )
            with self._singleton_lock:
                setattr(self, attribute, model)
                if projection:
                    self._projection_key = key
                else:
                    self._model_key = key
                return model

    def delta_embedder(self):
        """Daemon-resident corpus-embedding session for watched-file deltas.

        One reusable session serves every incremental file change instead of a
        multi-second cold load per changed file. Keyed by the active profile's
        corpus placement, so a placement change rebuilds it; gated by the shared
        circuit breaker, so a suspect corpus-embedding role refuses the session
        (the watcher defers the work) instead of re-running a failing device.
        Raises when construction fails or the breaker is open; the caller treats
        that as a deferred delta, never a crash.
        """
        from daecore.inference.profile import (
            ModelRole,
            ResidencyRefused,
            breaker_snapshot,
            note_failure,
            placement,
            should_attempt,
        )
        from daecore.inference.providers import embedder_providers

        corpus = placement(ModelRole.CORPUS_EMBEDDING)
        cfg = self.config()
        key = (cfg.embedder_model, corpus.realization, tuple(corpus.provider_chain))
        if not should_attempt(ModelRole.CORPUS_EMBEDDING):
            snapshot = breaker_snapshot(ModelRole.CORPUS_EMBEDDING)
            with self._singleton_lock:
                previous = self._delta_embedder
                self._delta_embedder = None
                self._delta_embedder_key = None
            self._close_embedding_view(previous)
            raise ResidencyRefused(
                f'corpus embedding is {snapshot.state} '
                f'({snapshot.last_failure_reason}); deferring live updates'
            )
        with self._singleton_lock:
            self._ensure_open()
            if self._delta_embedder is not None and self._delta_embedder_key == key:
                return self._delta_embedder
        from daecore.inference.execution import request_lock

        with request_lock(self._model_build_lock, provider=corpus.provider_chain[0], availability_wait=False):
            with self._singleton_lock:
                if (
                    self._delta_embedder is not None
                    and self._delta_embedder_key == key
                ):
                    return self._delta_embedder
            try:
                peer = self._sharing_peer(key)
                model = make_embedder(
                    providers=embedder_providers(),
                    model_id=cfg.embedder_model,
                    **({'share_with': peer} if peer is not None else {}),
                )
            except Exception as exc:
                from daecore.inference.role_health import ROLE_HEALTH

                note_failure(
                    ModelRole.CORPUS_EMBEDDING,
                    exc,
                    context='resident session construction failed',
                )
                ROLE_HEALTH.failed(ModelRole.CORPUS_EMBEDDING, exc, provider=corpus.provider_chain[0])
                # ResidencyRefused = "already fed the breaker": the embed path
                # re-raises it without a second note_failure.
                raise ResidencyRefused(
                    f'resident session construction failed: '
                    f'{exception_text.reason(exc)}'
                ) from exc
            with self._singleton_lock:
                previous = self._delta_embedder
                self._delta_embedder = model
                self._delta_embedder_key = key
            self._close_embedding_view(previous)
            return model

    def mark_primed(self, model) -> None:
        """Record completed inference by ``model`` while it is still the published query model."""
        with self._singleton_lock:
            if self._model is model:
                self._model_primed = True

    def retire(self) -> tuple[object, ...]:
        """Detach background views and the query model for shutdown.

        The caller holds the model build and singleton locks and takes over
        closing what this returns.
        """
        views = (self._projection_model, self._delta_embedder, self._model)
        self._projection_model = self._delta_embedder = self._model = None
        self._model_primed = False
        self._projection_key = self._delta_embedder_key = self._model_key = None
        return views

    def _close_embedding_view(self, previous):
        close = getattr(previous, 'close', None)
        if callable(close):
            try:
                close()
            except BaseException:
                # Publication can replace a view before its native release
                # finishes. Keep failed cleanup owned for shutdown's retry.
                self._keep_failed_close(previous)
                raise
