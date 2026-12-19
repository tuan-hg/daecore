from __future__ import annotations

from pathlib import Path
from typing import Any

from daecore.retrieval.build.contract import BUILD_STATE_VERSION, BuildSemanticContract
from daecore.storage.index import schema


def install_controlled_embedder_assets(root: Path, monkeypatch) -> Path:
    """Keep model I/O out of builds that supply their own embedding double."""
    from daecore.inference import passage_geometry
    from tests._helpers.chunk_geometry import character_geometry

    bundle = root / 'bundle'
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / 'model.onnx').write_bytes(b'controlled build model')
    for name in ('stage_embedder_bundle', 'resolve_staged_embedder_bundle'):
        monkeypatch.setattr(passage_geometry, name, lambda *_args, **_kwargs: bundle)
    monkeypatch.setattr(
        passage_geometry, 'passage_geometry_for_config', lambda *_args, **_kwargs: character_geometry(),
    )
    return bundle


def make_build_semantic_contract(**overrides: Any) -> BuildSemanticContract:
    values: dict[str, Any] = {
        "build_state_version": BUILD_STATE_VERSION,
        "index_schema_version": str(schema.SCHEMA_VERSION),
        "resolved_config_sha256": "0" * 64,
        "reader_contract_version": 1,
        "chunking_contract_version": 1,
        "resolver_contract_version": 1,
        "embedding_contract_version": 1,
        "projection_contract_version": 1,
        "word_rule": "words",
        "passage_counter_sha256": "9" * 64,
        "passage_total_tokens": 1024,
        "embedder_model": "model",
        "embedder_dim": 3,
        "embedder_max_seq": 16,
        "embedder_artifacts": (),
        "tokenizer_artifacts": (),
        "precision": "float32-le",
        "encrypted_index": False,
        "embed_compat_contract": "test-embedding-compatibility",
        "corpus_embed_provider": "CPUExecutionProvider",
        "corpus_embed_realization": "int8-cpu",
        "query_embed_realization": "int8-cpu",
        "execution_profile": "cpu.r4",
    }
    values.update(overrides)
    return BuildSemanticContract(**values)


def begin_candidate_checkpoint(conn, *, contract, build_id, started_at, basis=None):
    from daecore.retrieval.build.state import initialize_ledger_build_state

    initialize_ledger_build_state(
        conn, contract=contract, basis={} if basis is None else basis, build_id=build_id, started_at=started_at,
        watermark_epoch=1, watermark_micro=1.0, copied={}, fork={},
    )
