"""Put imported memories in the search index under one generation lease."""
from __future__ import annotations

from pathlib import Path

from daecore import file_probe


def addition_index_target(base):
    """Return the serving path, or prove a private first generation can be reserved."""
    from daecore.storage.index.generations import candidates
    from daecore.storage.index.pointer import resolve_index_path

    serving = resolve_index_path(base)
    if file_probe.path_exists(serving):
        return serving
    candidates.refuse_next_generation_candidate(base)
    return None


def _start_first_generation(conn, config, dimensions: int) -> None:
    """Set up an index that holds no documents, so it can be served with the imported memories alone."""
    from daecore.config import registry_signature
    from daecore.inference import passage_geometry
    from daecore.retrieval.build.identity import (
        resolved_config_sha256_from_configs,
        semantic_contract_for_build,
        stamp_index_identity,
    )
    from daecore.storage.index import metadata
    from daecore.storage.index.chunk_projection import init_schema
    from daecore.workspace.registry import Registry

    init_schema(conn, embed_dim=dimensions)
    contract = semantic_contract_for_build(
        config, resolved_config_sha256=resolved_config_sha256_from_configs(()),
        encrypted_index=True, passage_counter_sha256='0' * 64, passage_total_tokens=1,
        embedder_bundle_path=passage_geometry.stage_embedder_bundle(config.embedder_model),
    )
    empty_signature = registry_signature(Registry(), config.embedder_model, config.reranker_model,
                                         authority_geometry_hash=config.authority_geometry_hash)
    stamp_index_identity(conn, config, embedder_model=config.embedder_model, embedder_dim=dimensions,
                         watermark=metadata.IndexWatermark.now(), config_hash=empty_signature)
    for key, value in contract.serving_meta().items():
        metadata.set_meta(conn, key, value)


def _verify_first_generation(target, records, *, encryption_key, dimensions: int, roots) -> None:
    """Read the completed private generation before it is made visible. Keyword and payload writes become readable
    when the index connection commits."""
    from contextlib import closing
    from itertools import batched

    from daecore.memory.projection_readback import verify_selected_projection
    from daecore.storage.index import connections

    with (closing(connections.open_db_readonly(target, encryption_key=encryption_key)) as private,
          closing(records()) as additions):
        for batch in batched(additions, 64):
            verify_selected_projection(private, batch, dimensions=dimensions, citation_roots=roots)


def project_additions(config, records, *, encryption_key, undo, roots, kept=None, scopes=(), on_embed=None, on_projected=None):
    """Project the selected canonical rows under one generation lease, then return the generation verified."""
    import hashlib
    from contextlib import closing
    from itertools import batched

    from daecore.memory.index_projection import project_selected
    from daecore.memory.projection_readback import (
        project_linked_citations,
        require_projection_profile,
    )
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.retrieval.embedders import BuildEmbedderLease
    from daecore.storage.index import connections, model_policy
    from daecore.storage.index.generations import candidates, lease, publication

    require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
    from daecore.testing.crashpoints import crashpoint

    base = Path(config.index_path)
    dimensions = model_policy.infer_embed_dim(config.embedder_model)
    judgements = hashlib.sha256()
    scopes = frozenset(scopes)
    with lease.generation_lease(base):
        serving = addition_index_target(base)
        first = serving is None
        target = candidates.begin_generation(base) if first else serving
        undo.select_target(target, first=first)
        embedder = BuildEmbedderLease(model_id=config.embedder_model)
        try:
            with closing(connections.open_db(target, encryption_key=encryption_key)) as conn:
                with undo.track_catalog(conn):
                    if first:
                        _start_first_generation(conn, config, dimensions)
                    require_projection_profile(conn, config, dimensions)
                    if not first:
                        undo.capture(conn)
                    with closing(records()) as additions:
                        projected = project_selected(conn, additions, embedder=embedder, citation_roots=roots,
                                                     on_embed=on_embed, on_projected=on_projected)
                    if scopes:
                        with closing(kept()) as holders:
                            for batch in batched(holders, 64):
                                project_linked_citations(conn, batch, scopes, roots, judgements)
                                projected += len(batch)
                                if on_projected:
                                    on_projected(projected)
                    conn.commit(before_publish=undo.seal_rows)
                    crashpoint('import-index-descriptor-committed')
            if first:
                _verify_first_generation(target, records, encryption_key=encryption_key, dimensions=dimensions, roots=roots)
                crashpoint('import-private-generation-verified')
                publication.commit_generation(base, target, encryption_key=encryption_key)
                crashpoint('import-pointer-activated')
        finally:
            embedder.release()
    return target.name, judgements.hexdigest()


__all__ = ['addition_index_target', 'project_additions']
