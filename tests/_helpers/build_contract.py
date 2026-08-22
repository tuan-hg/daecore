from __future__ import annotations

from typing import Any

from daecore import storage
from daecore.retrieval.build.contract import BUILD_STATE_VERSION, BuildSemanticContract


def make_build_semantic_contract(**overrides: Any) -> BuildSemanticContract:
    values: dict[str, Any] = {
        "build_state_version": BUILD_STATE_VERSION,
        "index_schema_version": str(storage.SCHEMA_VERSION),
        "resolved_config_sha256": "0" * 64,
        "parser_contract_version": 1,
        "chunking_contract_version": 1,
        "facet_contract_version": 1,
        "embedding_contract_version": 1,
        "projection_contract_version": 1,
        "passage_counter_sha256": "9" * 64,
        "passage_total_tokens": 1024,
        "embedder_model": "model",
        "embedder_dim": 3,
        "embedder_max_seq": 16,
        "embedder_artifacts": (),
        "tokenizer_artifacts": (),
        "classifier_version": None,
        "classifier_artifacts": (),
        "tau_version": None,
        "precision": "float32-le",
        "encrypted_index": False,
        "embed_compat_contract": "gte-modernbert-int8.query-cpu.v1",
        "corpus_embed_provider": "CPUExecutionProvider",
        "corpus_embed_realization": "int8-cpu",
        "query_embed_realization": "int8-cpu",
        "execution_profile": "cpu.v1",
    }
    values.update(overrides)
    return BuildSemanticContract(**values)
