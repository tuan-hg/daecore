"""A serving-owned view of the update-start representation.

One worker owns both read transactions for the view's lifetime. It serializes
calls rather than sharing active SQLite connections across threads. The normal
tool guard still owns deadlines and slots. The fence handshake drains writers
before capture and closes this view before model loading or cutover.
"""
from __future__ import annotations

import dataclasses
import inspect as signatures
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path

from mcp.shared.exceptions import MCPError

from daecore import read_posture
from daecore._exclusive_lock import LockFault
from daecore.enablement import sentinel_state
from daecore.inference.execution import inference_request
from daecore.memory.canonical.erasure_ledger import daecore_home_for, erasure_admission
from daecore.memory.consent import consent_state
from daecore.memory.forget import unresolved_forget_requests
from daecore.operations.frozen_read import FrozenReadRefused
from daecore.server import content_access, tool_audit
from daecore.server.reads.pagination import access_binding
from daecore.server.scoping import load_registry_or_none
from daecore.server.tools import admin, browse, inspect, recall
from daecore.time_utils import utc_now

_HANDLERS = {'browse': browse.browse, 'inspect': inspect.inspect,
             'health': admin.health, 'recall': recall.recall}


class _SnapshotBackend:
    def __init__(self, reader):
        self.reader = reader

    def __getattr__(self, name):
        return getattr(self.reader, name)

    @contextmanager
    def query_snapshot(self, **_options):
        yield self


class _SnapshotStore:
    """The canonical read interface, over the already pinned transaction."""

    def __init__(self, reader):
        self.backend = _SnapshotBackend(reader)

    def get(self, record_id):
        return self.backend.get_record(record_id)

    def observe(self, record_id):
        return self.backend.observe_record(record_id)

    def predecessors_of(self, record_id):
        return self.backend.predecessors_of(record_id)

    def subject_events_for_record(self, record_id):
        return self.backend.subject_events_for_record(record_id)

    def pending_projection_observations(self, **options):
        return self.backend.pending_projection_observations(**options)

    def delivered_queries_for(self, record_id, **options):
        return self.backend.query_occurrences_for_record(record_id, **options)

    def delivered_query_count_for(self, record_id):
        return self.backend.query_occurrence_count_for_record(record_id)


def _policy(registry, consent):
    return {'registry': dataclasses.asdict(registry) if registry is not None else {}, 'consent': consent}


class FrozenReads:
    """Explicit facade, pinned by the authenticated update handshake.

    Open only after ordinary writes and read completions have drained. Serving
    owns its resources and shutdown; callers own no model and cannot reopen a
    cold one. Every admission and publication rechecks live security and erasure.
    Recall borrows resident models; only inference-safety coordination may write.
    """

    def __init__(self, serving, capability, *, owner_check=None):
        self.capability = capability
        self.frozen_at = capability.frozen_at
        self.tool_limits = serving.tool_limits
        self._serving = serving
        self._owner_check = owner_check
        self._stack = ExitStack()
        self._close_lock = threading.Lock()
        self._responses = threading.Condition()
        self._response_count = 0
        self._release = None
        self._forget_stop = threading.Event()
        self._forget_thread = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='daecore-frozen-read')
        self._store = self._searcher = self._model = None
        # The health report captured when the view opened, with the operator's figures;
        # the health tool serves it, trimmed to each request, for the whole window.
        self.captured_health = None

    @classmethod
    def open(cls, serving, capability, *, owner_check=None):
        view = cls(serving, capability, owner_check=owner_check)
        try:
            return view.start()
        except BaseException:
            view.close()
            raise

    def start(self, *, timeout=None):
        """Pin the view; its owner must close it even after a capture timeout."""
        self._executor.submit(self._capture).result(timeout=timeout)
        if self.capability.forget_at is not None or self._owner_check is not None:
            self._forget_thread = threading.Thread(target=self._watch_forget,
                                                  name='daecore-frozen-forget', daemon=True)
            self._forget_thread.start()
        return self

    def _capture(self):
        config, self._searcher, self._model = self._stack.enter_context(
            self._serving.frozen_resources(self))
        self._config = deepcopy(config)
        self.registry = deepcopy(load_registry_or_none())
        self.consent = deepcopy(consent_state())
        store = self._stack.enter_context(self._serving.inspection_store())
        if store is not None:
            reader = self._stack.enter_context(store.backend.query_snapshot(frozen=True))
            self._store = _SnapshotStore(reader)
        self._erasure_floor = self._store.backend.erasure_generation_floor() if self._store is not None else 0
        if self._searcher is not None:
            self._stack.enter_context(self._searcher.read_snapshot(frozen=True))
            if self._store is not None:
                self._store.backend.attach_query_snapshot(self._searcher.conn, include_metadata=True)
        with read_posture.bind(self):
            self.check('health')
            self.captured_health = deepcopy(admin.health.__wrapped__(telemetry=True))

    def config(self):
        return self._config

    def sources(self, *, timeout):
        """Read the actual pinned paths as well as the cached configuration."""
        from daecore.daemon.maintenance.identity import frozen_read_sources

        def observe():
            self.check('health')
            result = frozen_read_sources(self._config)
            result['store_file'] = str(self._store.backend.store_path.resolve()) if self._store else None
            if self._searcher is None:
                result.update(index_file=None, index_generation=-1)
            else:
                path = next(row[2] for row in self._searcher.conn.execute('PRAGMA database_list')
                            if row[1] == 'main')
                result.update(index_file=str(Path(path).resolve()),
                              index_generation=self._searcher.generation or 0)
            return result

        return self._executor.submit(observe).result(timeout=timeout)

    def memory_store(self, *, prepare=True):
        return self._store

    @contextmanager
    def inspection_store(self):
        yield self._store

    @contextmanager
    def inspection_index(self):
        yield self._searcher.conn if self._searcher is not None else None

    def searcher(self, *, allow_build=True):
        return self._searcher

    def query_searcher(self):
        from daecore.server.lifecycle import ServingWarming

        if self._searcher is not None and self._searcher.reranker.status == 'cold':
            raise ServingWarming('reranker')
        return self._searcher

    def embed(self, text):
        from daecore.retrieval.query_cache import QUERY_EMBEDDINGS
        from daecore.retrieval.searcher import query_variant_pairs
        from daecore.server.lifecycle import ServingWarming

        if self._model is None:
            raise ServingWarming('embedder')
        # This bounded cache is memory-only and bound to the retained session.
        # The ordinary serving entry point could construct a cold replacement.
        return query_variant_pairs(self._model, text, cache=QUERY_EMBEDDINGS)

    def search_capacity(self):
        return self._serving.search_capacity()

    def rerank_degradation(self):
        return self._serving.rerank_degradation()

    def index_build_in_progress(self):
        return False

    def index_fault(self):
        return None  # A faulty generation never opens a searcher, so the pinned view has no index fault.

    def admit(self, tool):
        try:
            self.capability.read_time(tool, now=utc_now())
        except FrozenReadRefused:
            if tool in _HANDLERS:
                self._revoke()
            raise
        if tool not in _HANDLERS:
            raise FrozenReadRefused(self.capability.retry_after_sec)

    def check(self, tool):
        """On the snapshot worker, check eligibility without converging state."""
        now = utc_now()
        try:
            self.capability.read_time(tool, now=now)
            if self._owner_check is not None:
                try:
                    self._owner_check()
                except LockFault:
                    # Daecore's own fault, never an update refusal; the view is still revoked below.
                    raise
                except Exception as exc:  # noqa: BLE001 - lost owner proof is an update refusal
                    raise FrozenReadRefused(self.capability.retry_after_sec) from exc
            with read_posture.bind(None):
                if sentinel_state(scope='user') != 'enabled':
                    raise FrozenReadRefused(self.capability.retry_after_sec)
                content_access.check_frozen_content_access(tool, self._config)
                requests = unresolved_forget_requests(self._config)
                if any(row.status == 'executing' or row.execute_after <= now for row in requests):
                    raise FrozenReadRefused(self.capability.retry_after_sec)
                erasure = erasure_admission(daecore_home_for(self._config), generation_floor=self._erasure_floor,
                                           key_config=self._config)
                if erasure.generation != self._erasure_floor:
                    raise FrozenReadRefused(self.capability.retry_after_sec)
                if access_binding(_policy(load_registry_or_none(), consent_state())) != access_binding(
                        _policy(self.registry, self.consent)):
                    raise FrozenReadRefused(self.capability.retry_after_sec)
        except Exception:
            # A lost security or erasure proof revokes the whole view, never
            # just this call. The fence owns drain/closure after revocation.
            self._revoke()
            raise

    def submit(self, tool, operation, *, deadline=None, check_complete=None):
        """Return the actual snapshot-worker future to the request's deadline owner.

        ``operation`` includes preparing the reply, so the second check covers the prepared reply.
        """
        self.admit(tool)

        def execute():
            with read_posture.bind(self), inference_request(deadline=deadline):
                self.check(tool)
                result = operation()
                self.check(tool)
                if check_complete is not None:
                    check_complete()
                return result

        return self._submit(tool, execute)

    def _submit(self, tool, operation):
        self.admit(tool)
        try:
            return self._executor.submit(operation)
        except RuntimeError:
            # Closure may win between eligibility and submission. Preserve the
            # update refusal; an unrelated executor failure still propagates.
            self.admit(tool)
            raise

    def call(self, tool, **arguments):
        """Use the existing guarded handler; non-read tools are never queued."""
        audit = tool_audit.current_call_audit()
        if audit is not None:
            audit.frozen = True
        try:
            self.admit(tool)
            handler = _HANDLERS[tool]
            signatures.signature(handler).bind(**arguments)
            with read_posture.bind(self):
                return handler(**arguments)
        except FrozenReadRefused as exc:
            raise MCPError(**exc.error) from exc

    def _watch_forget(self):
        while not self._forget_stop.is_set():
            try:
                self.capability.read_time('health', now=utc_now())
                if self._owner_check is not None:
                    self._owner_check()
            except Exception:  # noqa: BLE001 - lost ownership revokes the idle view as well as its calls
                self._revoke()
                return
            remaining = (self.capability.forget_at - utc_now()).total_seconds() if self.capability.forget_at else 60.0
            self._forget_stop.wait(max(0.0, min(remaining, 0.25 if self._owner_check is not None else 60.0)))

    def _revoke(self):
        with self._responses:
            self.capability.close()
        self._forget_stop.set()
        with self._close_lock:
            if self._release is None:
                self._release = self._executor.submit(self._stack.close)
                self._release.add_done_callback(lambda _future: self._executor.shutdown(wait=False))
            return self._release

    def close(self, *, timeout=None):
        deadline = time.monotonic() + timeout if timeout is not None else None

        def remaining():
            return max(0.0, deadline - time.monotonic()) if deadline is not None else None

        release = self._revoke()
        try:
            release.result(timeout=remaining())
            with self._responses:
                if not self._responses.wait_for(lambda: self._response_count == 0, timeout=remaining()):
                    raise TimeoutError('the frozen responses have not finished')
        finally:
            if release.done():
                self._executor.shutdown(wait=True)
                thread = self._forget_thread
                if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                    thread.join(timeout=remaining())
                    if thread.is_alive():
                        raise TimeoutError('the frozen forget watcher has not stopped')

    def begin_response(self):
        """Own the HTTP reply until its last write or disconnect, including SDK work."""
        with self._responses:
            self.admit('health')
            self._response_count += 1

    def end_response(self):
        with self._responses:
            self._response_count -= 1
            self._responses.notify_all()

    def check_response(self):
        """Recheck live privacy and ownership without touching the snapshot connection."""
        self.check('health')
        self.admit('health')

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


__all__ = ['FrozenReads']
