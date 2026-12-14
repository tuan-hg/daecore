"""Canonical-memory projection into the served index under its writer lease."""
from __future__ import annotations

from daecore.storage.database import DB_ERRORS
from daecore.storage.index import connections


class MemoryProjection:
    def __init__(self, *, config, model, store, handoff):
        self.config = config
        self._get_model = model
        self._store = store
        self._embedding_handoff = handoff

    def _citation_roots(self, record):
        from daecore.memory.citation_upkeep import workspace_roots

        return workspace_roots(store=self._store()) if record.citations else None

    def upsert(self, record) -> None:
        """Outbox consumer: upsert one flushed memory record's index row.

        Runs on the drainer thread, never the agent's call path. Opens a short
        per-record write connection (the searcher's read connection stays
        untouched) and invalidates the searcher's rowid caches so the new row is
        immediately recallable. Raising is fine — the drainer contains it; the
        record itself is already durable and the next full reindex reconciles.
        """
        from daecore.memory import index_projection
        from daecore.storage.index import generations as gens

        cfg = self.config()
        db_path = str(cfg.index_path)
        from daecore.memory.projection_outbox import ProjectionDeferred

        # Check for an eligible write before spending a model turn. If no index
        # exists yet, leave the obligation pending: a first build may already have
        # passed its memory snapshot, so acknowledging here could lose the record
        # when that build publishes.
        with gens.memory_projection_lease(cfg.index_path):
            if not gens.index_exists(cfg.index_path):
                raise ProjectionDeferred('no serving index exists yet')
        # index_exists resolves the pointer: the generational layout retires the
        # bare index.db, so a raw Path(db_path).exists() gate would always be False
        # once a build has gone generational.
        # parallel=None reuses the daemon-owned model route (the persistent
        # model worker for its provider). parallel=1 would spawn a
        # new fastembed worker PER record (subprocess + ONNX reload each time) and,
        # fatally for custom
        # encoders like gte — the worker can't see the runtime add_custom_model
        # registration, so every remember() under gte would raise "not supported".
        model = self._get_model()
        from daecore.inference.model.registry import get_embed_spec

        identity = getattr(model, 'execution_identity', None)
        vec = self._embedding_handoff.take(
            record.content, identity, dimension=get_embed_spec(cfg.embedder_model).dim,
        )
        if vec is not None:
            # The hint carries no publication authority. Recheck the current
            # canonical incarnation, consent and exact text after consuming it.
            from daecore.memory.consent import imported_record_is_eligible

            store = self._store()
            current = store.get(record.id) if store is not None else None
            if (current is None or not current.is_current or not imported_record_is_eligible(current)
                    or current.incarnation_id != record.incarnation_id or current.content != record.content):
                raise ProjectionDeferred('canonical memory changed before vector handoff')
            if getattr(model, 'execution_identity', None) != identity:
                vec = None
        if vec is None:
            embedding = model.embed([record.content], batch_size=1, parallel=None)
            vec = next(iter(embedding))
        vec = vec.tolist() if hasattr(vec, 'tolist') else list(vec)
        roots = self._citation_roots(record)
        with gens.memory_projection_lease(cfg.index_path) as window:
            if not gens.index_exists(cfg.index_path):
                raise ProjectionDeferred('serving index disappeared before projection')
            conn = connections.open_db(db_path)
            try:
                from daecore.storage.index.search_atoms import chunk_vector_relation

                chunk_vector_relation(conn)
                with window.write(conn, record.id):
                    index_projection.project_record(conn, record, vec, citation_roots=roots)
                conn.commit()
            finally:
                try:
                    conn.close()
                except DB_ERRORS:  # nothing is left to undo after the commit
                    pass

    def links(self, record) -> None:
        """Outbox consumer: refresh one record's links after its citations or
        notes changed. Its text and vector did not, so no model is loaded; a
        short write connection under the publication lease, like an upsert's."""
        from daecore.memory import index_projection
        from daecore.memory.projection_outbox import ProjectionDeferred
        from daecore.storage.index import generations as gens

        cfg = self.config()
        roots = self._citation_roots(record)
        with gens.memory_projection_lease(cfg.index_path) as window:
            if not gens.index_exists(cfg.index_path):
                raise ProjectionDeferred('no serving index exists yet')
            conn = connections.open_db(str(cfg.index_path))
            try:
                with window.write(conn, record.id):
                    index_projection.project_links(conn, record, citation_roots=roots)
                conn.commit()
            finally:
                conn.close()

    def remove(self, memory_id: str) -> None:
        """Remove a retired memory from the search index, including a replacement retired by undo.

        This opens a short write connection. A later full reindex can retry a failed removal from the store.
        """
        from daecore.memory import index_projection
        from daecore.storage.index import generations as gens

        self._embedding_handoff.discard_record(memory_id)
        cfg = self.config()
        db_path = str(cfg.index_path)
        from daecore.memory.projection_outbox import ProjectionDeferred

        with gens.memory_projection_lease(cfg.index_path) as window:
            if not gens.index_exists(cfg.index_path):
                raise ProjectionDeferred('no serving index exists yet')
            conn = connections.open_db(db_path)
            try:
                from daecore.storage.index.search_atoms import chunk_vector_relation

                chunk_vector_relation(conn)
                with window.write(conn, memory_id):
                    index_projection.remove_record(conn, memory_id)
                conn.commit()
            finally:
                try:
                    conn.close()
                except DB_ERRORS:  # nothing is left to undo after the commit
                    pass

    def publish_file(self, publication, database) -> None:
        """Outbox consumer: publish one imported file whole from its canonical record, read through ``database``, the
        worker's own connection."""
        from daecore.memory.mirrored_documents import publish_queued_file

        publish_queued_file(self.config().index_path, database, publication)

    def project(self, record) -> None:
        """Keep current memory projected for query-time filtering."""

        from daecore.memory.consent import imported_record_is_eligible

        if not record.is_current or not imported_record_is_eligible(record):
            self.remove(record.id)
        else:
            self.upsert(record)

