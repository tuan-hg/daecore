"""A synthetic index for tests of readers and serving, without model assets."""
from daecore import storage
from daecore.config import Config
from daecore.storage import index_generations as gens
from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta


def config_for_index(path):
    return Config(path.parent, None, path, storage.EMBED_MODEL, storage.RERANKER_MODEL, ())


def create_index(path):
    conn = storage.open_db(path)
    try:
        storage.init_schema(conn)
        stamp_build_contract_meta(conn, character_geometry())
    finally:
        conn.close()


def publish_index(base):
    path = gens.begin_generation(base)
    create_index(path)
    gens.commit_generation(base, path)
    return path
