"""An update's pass over memory search: queue what the index lacks, publish it, then read it all back."""
from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from daecore.memory.consent import consent_state, imported_record_is_eligible
from daecore.memory.index_projection import (
    _projection_matches,
    project_links,
    project_record,
    remove_record,
)
from daecore.memory.projection_outbox import IndexQueryWithdrawalJournal, OutboxDrainer
from daecore.memory.projection_readback import read_projection_rows, require_projection_profile
from daecore.memory.records.schema import MemoryRecord
from daecore.storage.index import connections, model_policy, vector_encoding
from daecore.storage.index.generations import generation_lease, index_exists

# How many imported files share one index save. Opening and closing the index costs far more than checking a file.
_FILES_PER_SAVE = 100


def converge_projection(
    config, store, *, fence, embed_fn: Callable[[list[str]], Any],
    on_progress: Callable[[int], None] | None = None,
) -> dict:
    """Finish and verify canonical memory projection under a containing fence.

    The existing outbox owns replay and acknowledgement. This explicit update pass can retry previously capped work
    once the environment has changed; a stalled or failing obligation stops convergence rather than pretending an
    empty completed-work count means success. ``on_progress`` counts what changed in search, not what was checked.
    """
    _require_fence(fence)
    consent = consent_state()
    expected = _searchable(store, consent)
    index = _ServingIndex(config)
    if not index_exists(index.path):
        if expected or (store is not None and store.database.pending_projection(limit=1)):
            raise RuntimeError('memory projection requires a serving index')
        return _result({}, 0)
    served = index.read()
    if store is None:
        return _result({}, _withdraw_without_store(index.path, served))
    from daecore.memory.citation_upkeep import workspace_roots

    projector = _Projector(index, served, consent, workspace_roots(store=store), embed_fn)
    projector.queue_differences(store.database, expected)
    completed = _publish_queued(store.database, projector, on_progress)
    # Read the canonical rows back independently rather than treating a projector callback's input as proof of the
    # final store. This full scan belongs to offline update verification.
    return _result(projector.verified_rows(_searchable(store, consent)), completed)


def _require_fence(fence) -> None:
    from daecore.operations.context import current_operation_context
    from daecore.operations.contract import Authority, Effect

    if current_operation_context() is not fence.operation_context:
        raise RuntimeError('projection convergence requires its active containing fence')
    fence.operation_context.require(Authority.CANONICAL_STORE, Effect.MUTATE)
    fence.operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)


def _searchable(store, consent) -> dict[str, MemoryRecord]:
    """The memories search must hold, by id."""
    records = [] if store is None else store.list_records(include_inactive=True)
    return {record.id: record for record in records if _is_searchable(record, consent)}


def _is_searchable(record: MemoryRecord, consent) -> bool:
    return record.is_current and imported_record_is_eligible(record, consent)


def _result(rows: dict[str, dict], completed: int) -> dict:
    digest = hashlib.sha256()
    for record_id, row in sorted(rows.items()):
        digest.update(record_id.encode('utf-8') + b'\0' + row['_embedding'])
    return {'memory_records': len(rows), 'completed_obligations': completed, 'vector_sha256': digest.hexdigest()}


@dataclass(frozen=True)
class _Served:
    """What the serving index holds for memory: rows, written links and cited statuses, each by memory id."""

    rows: dict[str, dict]
    links: dict[str, dict[str, str]]
    statuses: dict[str, dict]

    @property
    def ids(self) -> set[str]:
        return {*self.rows, *self.links, *self.statuses}


class _ServingIndex:
    def __init__(self, config) -> None:
        self._config = config
        self.path = config.index_path
        self.dimensions = model_policy.infer_embed_dim(config.embedder_model)

    def read(self) -> _Served:
        from daecore.storage.index.lexical import require_coverage

        with generation_lease(self.path):
            conn = connections.open_db_readonly(self.path, allow_wal=True)
            try:
                require_projection_profile(conn, self._config, self.dimensions)
                require_coverage(conn)
                return _Served(*read_projection_rows(conn))
            finally:
                conn.close()

    @contextmanager
    def writing(self):
        """One leased transaction, committed only when the caller's block ends without an error."""
        with generation_lease(self.path):
            conn = connections.open_db(self.path)
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()


def _withdraw_without_store(index_path, served: _Served) -> int:
    """Finish pending query withdrawals where no memory store exists; projected memories there are a fault."""
    from daecore.paths import store_presence

    if served.ids:
        raise RuntimeError('projected memories exist but their canonical store is absent')

    def prove_no_links(_result_ids):
        if store_presence()[0] != 'absent':
            raise RuntimeError('canonical store absence was not proven during query withdrawal')

    withdrawals = IndexQueryWithdrawalJournal(index_path)
    completed = 0
    while pending := withdrawals.pending():
        for item in pending:
            if not withdrawals.apply(item, prove_no_links):
                raise RuntimeError('corpus query withdrawal did not converge')
            completed += 1
    return completed


class _Projector:
    """Writes one memory's search rows at a time, reusing a stored vector only for the same text."""

    def __init__(self, index: _ServingIndex, served: _Served, consent, citation_roots, embed_fn) -> None:
        self.index = index
        self._served = served
        self._consent = consent
        self._roots = citation_roots
        self._embed = embed_fn

    def queue_differences(self, database, expected: dict[str, MemoryRecord]) -> None:
        for record_id, record in expected.items():
            if not self._matches(record, self._served):
                database.enqueue_projection(record_id)
        for record_id in self._served.ids - expected.keys():
            database.enqueue_projection(record_id, 'delete')

    def verified_rows(self, expected: dict[str, MemoryRecord]) -> dict[str, dict]:
        served = self.index.read()
        if (served.rows.keys() != expected.keys() or served.ids - expected.keys()
                or not all(self._matches(record, served) for record in expected.values())):
            raise RuntimeError('memory projection readback differs from the canonical population')
        return served.rows

    def _matches(self, record: MemoryRecord, served: _Served) -> bool:
        return _projection_matches(
            record, served.rows.get(record.id), served.links.get(record.id, {}), served.statuses.get(record.id, {}),
            dimensions=self.index.dimensions, citation_roots=self._roots,
        )

    def project(self, record: MemoryRecord) -> None:
        if not _is_searchable(record, self._consent):
            self.remove(record.id)
            return
        vector = self._stored_vector(record) or self._embedded(record.content)
        with self.index.writing() as conn:
            project_record(conn, record, vector, consent=self._consent, citation_roots=self._roots)

    def remove(self, record_id: str) -> None:
        with self.index.writing() as conn:
            remove_record(conn, record_id)

    def refresh_links(self, record: MemoryRecord) -> None:
        with self.index.writing() as conn:
            project_links(conn, record, consent=self._consent, citation_roots=self._roots)

    def _stored_vector(self, record: MemoryRecord) -> bytes | None:
        """The vector search already holds for this memory's text, unless it is damaged."""
        import numpy as np

        from daecore.storage.index.vector_encoding import encoded_vector_size

        prior = self._served.rows.get(record.id)
        if prior is None or prior['content'] != record.content:
            return None
        vector = prior.get('_embedding')
        if vector is None or len(vector) != encoded_vector_size(self.index.dimensions):
            return None
        return vector if np.isfinite(vector_encoding.unpack_embedding(vector)).all() else None

    def _embedded(self, text: str):
        vectors = iter(self._embed([text]))
        vector = next(vectors)
        if next(vectors, None) is not None:
            raise RuntimeError('embedder returned more vectors than requested')
        return vector


class _FilePublisher:
    """Publishes imported files in groups for a queue worker that asks for one at a time.

    A file its group could not settle is published alone, so the worker records that file's own failure.
    """

    def __init__(self, index_path, *, due_at: float) -> None:
        self._index_path = index_path
        self._due_at = due_at
        self._tried: set[int] = set()
        self._settled: dict[int, bool] = {}
        self.unchanged = 0

    def __call__(self, publication, database) -> None:
        from daecore.memory.mirrored_documents import publish_queued_file

        if publication.seq not in self._tried:
            self._publish_group(publication, database)
        if publication.seq not in self._settled:
            publish_queued_file(self._index_path, database, publication)
        elif not self._settled[publication.seq]:
            self.unchanged += 1

    def _publish_group(self, publication, database) -> None:
        from daecore.memory.mirrored_documents import publish_queued_files

        due = database.pending_file_publications(limit=_FILES_PER_SAVE, due_at=self._due_at)
        group = {item.seq: item for item in (publication, *due) if item.seq not in self._tried}
        self._tried.update(group)
        try:
            self._settled.update(publish_queued_files(self._index_path, database, group.values()))
        except Exception:  # noqa: BLE001 - nothing was saved; publishing each file alone names the one at fault
            pass


def _publish_queued(database, projector: _Projector, on_progress: Callable[[int], None] | None) -> int:
    """Drain every queued change to search; raise when a pass makes no progress."""
    # One cutoff for the whole update: a file it cannot read is tried once, then waits for the daemon's next try,
    # so it never fails the update or keeps it running.
    started = time.time()
    withdrawals = IndexQueryWithdrawalJournal(projector.index.path)
    files = _FilePublisher(projector.index.path, due_at=started)
    drainer = OutboxDrainer(
        database, project=projector.project, remove=projector.remove,
        withdrawal_journal=withdrawals, withdraw_results=database.commit_query_result_link_removal,
        project_links=projector.refresh_links,
        publish_file=files,
    )

    def files_due() -> list:
        return database.pending_file_publications(due_at=started)

    # Every file publishes again, so a document the index lost without a queued publication is repaired too.
    database.queue_every_file_publication()
    completed = 0
    while database.pending_projection(limit=1) or files_due() or withdrawals.pending(limit=1):
        due = {item.seq for item in files_due()}
        step = drainer.drain_once(max_attempts=None, files_due_at=started)
        completed += step
        _report(on_progress, completed - files.unchanged, step)
        # A pass that only paused files it could not read left them no longer due, which is progress too.
        if step == 0 and {item.seq for item in files_due()} == due:
            pending = database.pending_projection(limit=1) or files_due()
            detail = pending[0].last_error if pending else 'query withdrawal remains pending'
            raise RuntimeError(f'memory projection did not converge: {detail or "no progress"}')
    return completed


def _report(on_progress: Callable[[int], None] | None, changed: int, step: int) -> None:
    if on_progress is None or not step:
        return
    try:
        on_progress(changed)
    except Exception:  # noqa: BLE001 - a display error cannot abort recovery
        pass


__all__ = ['converge_projection']
