"""Shared passive support snapshots and erasure admission."""
from contextlib import closing, contextmanager


@contextmanager
def upkeep_snapshot(store, index_path, *, config):
    """One passive support read, refused while erasure is owed or advances."""
    from daecore.memory.forget import erasure_convergence_required
    from daecore.storage.index import connections

    def applied():
        if erasure_convergence_required(config, store=store):
            raise RuntimeError('a forget is due but not yet applied; Daecore applies it before its next search or save')
        return store.database.erasure_generation_floor()

    before = applied()
    with store.database.query_snapshot() as reader, closing(connections.open_db_readonly(
            index_path, allow_wal=True, require_current_schema=True, metadata_only=True)) as index:
        index.execute('BEGIN')
        try:
            yield reader, index
        finally:
            index.rollback()
    if applied() != before:
        raise RuntimeError('a forget changed the support read; retry')


__all__ = ['upkeep_snapshot']
