"""A synthetic index for tests of readers and serving, without model assets."""
from contextlib import closing, contextmanager
from types import SimpleNamespace

from daecore.config import Config
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.storage.index import generations as gens
from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
from tests._helpers.execution_profile import stamp_active_embedding_execution


def config_for_index(path):
    """A config for this index whose canonical store lives under ``path.parent/.daecore``."""
    return Config(
        path.parent, None, path, model_policy.EMBED_MODEL, model_policy.RERANKER_MODEL, (),
        memory_root=path.parent / '.daecore' / 'memory',
    )


def create_index(path):
    conn = connections.open_db(path)
    try:
        chunk_projection.init_schema(conn)
        stamp_build_contract_meta(conn, character_geometry())
        # A real build records which execution produced its vectors; without
        # that identity the generation is an index fault and never serves.
        stamp_active_embedding_execution(conn)
        conn.commit()
    finally:
        conn.close()


def publish_index(base):
    path = gens.begin_generation(base)
    create_index(path)
    gens.commit_generation(base, path)
    return path


@contextmanager
def index_memory_snapshot(conn, store):
    """Real read-only index and canonical snapshots, including their SQL join."""
    from daecore.server.reads.links import LinkAccess, link_snapshot

    path = next(row[2] for row in conn.execute('PRAGMA database_list') if row[1] == 'main')
    with closing(connections.open_db_readonly(path, allow_wal=True)) as index:
        @contextmanager
        def read_snapshot(**_options):
            index.execute('BEGIN')
            try:
                yield
            finally:
                index.rollback()

        searcher = SimpleNamespace(conn=index, read_snapshot=read_snapshot)
        with link_snapshot(searcher, store, LinkAccess((), (), {}, {}, 'test')) as snapshot:
            yield snapshot
