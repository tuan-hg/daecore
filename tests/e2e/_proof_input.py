"""One encrypted memory and a small, deterministic CPU model for the update proof process."""
from __future__ import annotations

from contextlib import closing

from daecore.storage.index import model_policy
from tests._helpers.reranking import RerankerSession

DECISION = 'It was decided here to ship on Tuesday because the reviewers meet on Monday.'


def _vector(text: str):
    """The document and query share a direction when they both concern a decision."""
    first = [1., 0.] if 'decided' in text.casefold() else [0., 1.]
    return first + [0.] * (model_policy.infer_embed_dim(model_policy.EMBED_MODEL) - len(first))


def seed(config):
    from daecore.memory.index_projection import record_to_chunk
    from daecore.memory.store import MemoryStore
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.security import key_material
    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.generations import candidates, publication
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.execution_profile import (
        stamp_active_embedding_execution,
        write_execution_profile,
    )
    from tests._helpers.records import commit_test_records, make_record

    with operation_scope(INTERNAL_OPERATION_TYPES['key-material-provision'], initiator=Initiator.INTERNAL):
        key_material.bootstrap_master()
    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        write_execution_profile('cpu')
    record = make_record(DECISION)
    with (operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL),
          closing(MemoryStore(config)) as store):
        commit_test_records(store.database, [record])
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        target = candidates.begin_generation(config.index_path)
        with closing(connections.open_db(target)) as connection:
            embedding = _vector(record.content)
            chunk_projection.init_schema(connection, embed_dim=len(embedding))
            stamp_build_contract_meta(connection, character_geometry())
            stamp_active_embedding_execution(connection)
            chunk_projection.upsert_memory_chunk(connection, chunk=record_to_chunk(record),
                                                 embedding=embedding, now_epoch=0)
            connection.commit()
        publication.commit_generation(config.index_path, target)
    return record.id


class _Embedder:
    def embed(self, texts, **_kwargs):
        return [_vector(text) for text in texts]

    def close(self):
        pass


class _Reranker(RerankerSession):
    def query_window(self, _query):
        return None

    def rerank(self, query, passages, **_kwargs):
        terms = set(query.casefold().split())
        return [float(len(terms.intersection(passage.casefold().split()))) for passage in passages]


def use_offline_models():
    """Only the proof child substitutes the model assets and inference factories."""
    from daecore.inference.model import registry
    from daecore.inference.roles import lora_reranker
    from daecore.server import model_residency

    # The in-memory embedder has no model bundle to stage or verify.
    registry.embed_bundle = lambda _model: None
    registry.register_embed_model = lambda *_args, **_kwargs: None
    model_residency.make_embedder = lambda **_kwargs: _Embedder()
    lora_reranker.make_reranker = lambda **_kwargs: _Reranker()
