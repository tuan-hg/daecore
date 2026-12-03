"""Shared passive support snapshots and erasure admission."""
from contextlib import closing, contextmanager, nullcontext


@contextmanager
def upkeep_snapshot(store, index_path, *, config, withdrawals_only=False, include_text=False):
    """One passive support read, refused while erasure is owed or advances; with no ``index_path`` it reads
    the store alone and yields no index."""
    from daecore import read_posture
    from daecore.memory.forget import erasure_convergence_required
    from daecore.storage.database import sql_read_budget
    from daecore.storage.index import connections

    def applied():
        if erasure_convergence_required(config, store=store):
            raise RuntimeError('a forget is due but not yet applied; Daecore applies it before its next search or save')
        return store.database.erasure_generation_floor()

    before = applied()
    with store.database.query_snapshot(withdrawals_only=withdrawals_only) as reader:
        if index_path is None:
            with sql_read_budget((reader._connection(),)):
                yield reader, None
        elif (frozen := read_posture.current()) is not None:
            with frozen.inspection_index() as index:
                if index is None:
                    raise RuntimeError('no index holds the support judgments in this read window')
                with sql_read_budget((reader._connection(), index)):
                    yield reader, index
        else:
            from daecore.storage.index.payloads import payloads

            with closing(connections.open_db_readonly(index_path, allow_wal=True, require_current_schema=True,
                                                      metadata_only=not include_text)) as index, (
                payloads(index).lease() if include_text else nullcontext()
            ):
                index.execute('BEGIN')
                try:
                    with sql_read_budget((reader._connection(), index)):
                        yield reader, index
                finally:
                    index.rollback()
    if applied() != before:
        raise RuntimeError('a forget changed the support read; retry')


def recall_summary(store, *, config, now):
    """Both health reports read return counts under the same erasure and snapshot admission."""
    from daecore.memory.canonical import recall_returns

    if store is None:
        return recall_returns.summary(None, now, sharing=True)
    with upkeep_snapshot(store, None, config=config, withdrawals_only=True) as (reader, _index):
        return recall_returns.summary(reader._connection(), now, sharing=True)


__all__ = ['recall_summary', 'upkeep_snapshot']
