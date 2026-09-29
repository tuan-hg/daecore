"""Content-free readback of synthetic update pipelines in an installed runtime."""

from __future__ import annotations

import hashlib
import json
import time


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def snapshot(*, probe_models=False, verify_vectors=True):
    from daecore.storage.index_generations import GenerationLeaseHeldError

    # Update starts the daemon before returning. Its initial maintenance can
    # briefly own the generation lease; retry that contention, not other faults.
    deadline = time.monotonic() + 30
    while True:
        try:
            return _snapshot(probe_models=probe_models, verify_vectors=verify_vectors)
        except GenerationLeaseHeldError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)


def _snapshot(*, probe_models, verify_vectors):
    from daecore import storage
    from daecore.config.loader import load_config
    from daecore.daemon.maintenance.status import read_maintenance_status
    from daecore.inference import classifier, profile
    from daecore.memory.facet_restamp import needs_facet_restamp
    from daecore.memory.index_projection import _projection_matches
    from daecore.memory.projection_outbox import IndexQueryWithdrawalJournal
    from daecore.memory.reclassification import _existing_transition_store
    from daecore.reconcile import plan_current, stored_fingerprints_for
    from daecore.storage.citation_reading import read_citation_status_keys
    from daecore.storage.documents import read_memory_link_revisions
    from daecore.storage.index_generations import index_exists
    from daecore.workspace.registry import load_registry_cached

    # The predecessor supplies content and identity evidence. Only the candidate
    # is checked against the current vector format; keep no old decoder here.
    if verify_vectors:
        import numpy as np

        from daecore.storage.vector_encoding import encoded_vector_size, unpack_embedding

    config = load_config()
    dimensions = storage.infer_embed_dim(config.embedder_model)
    store = _existing_transition_store(config, recovery_ro=True)
    try:
        records = [] if store is None else store.list_records(include_inactive=True)
        pending = len(store.backend.pending_projection(limit=1000000)) if store else 0
        corpus = []
        corpus_atoms = []
        valid_corpus_vectors = 0 if verify_vectors else None
        memory_rows = {}
        memory_links = {}
        memory_statuses = {}
        embedding = {}
        if index_exists(config.index_path):
            conn = storage.open_db_readonly(config.index_path, allow_wal=True)
            try:
                for name in (
                    "schema_version",
                    "embedder_fingerprint",
                    "embed_compat_contract",
                    "corpus_embed_provider",
                    "corpus_embed_realization",
                    "query_embed_realization",
                    "geometry_version",
                    "chunking_contract_version",
                ):
                    embedding[name] = storage.get_meta(conn, name)
                from daecore.storage.search_atoms import chunk_vector_relation

                relation = chunk_vector_relation(conn)
                # The verifier reads an explicit installed predecessor before
                # updating it. That runtime owns its inline layout; only the
                # candidate must expose the current shared-payload reader.
                shared = conn.execute("SELECT 1 FROM sqlite_master WHERE name='shared_payloads'").fetchone() is not None
                if verify_vectors or shared:
                    from daecore.storage.index_payloads import hydrate_text_rows, payloads

                    def hydrate(rows):
                        return hydrate_text_rows(conn, rows)
                else:
                    def hydrate(rows):
                        return [dict(row) for row in rows]
                vector_column = 'embedding_ref' if shared else 'embedding'

                cursor = conn.execute(
                    f"SELECT chunks.*, v.{vector_column} AS _vector FROM chunks "
                    f"LEFT JOIN {relation} v ON v.rowid=chunks.rowid"
                )
                while batch := cursor.fetchmany(512):
                    rows = hydrate(batch)
                    if shared:
                        references = list(dict.fromkeys(row['_vector'] for row in rows if row['_vector'] is not None))
                        vectors = dict(zip(references, payloads(conn).read(references), strict=True))
                    for row in rows:
                        vector = row.pop('_vector')
                        row['_embedding'] = vectors.get(vector) if shared else vector
                        if row["memory_id"] is not None:
                            memory_rows[row["memory_id"]] = row
                        else:
                            if verify_vectors:
                                vector = row["_embedding"]
                                valid_corpus_vectors += int(
                                    vector is not None and len(vector) == encoded_vector_size(dimensions)
                                    and np.isfinite(unpack_embedding(vector)).all()
                                )
                            if row["parent_id"] is None or row["parent_id"] == row["id"]:
                                corpus_atoms.append([row["source_uid"], _digest(row["content"])])
                            corpus.append(
                                [
                                    row["id"],
                                    _digest(row["content"]),
                                    hashlib.sha256(row["_embedding"] or b"").hexdigest(),
                                    row["classifier_version"],
                                ]
                            )
                parent_versions = [
                    r[0]
                    for r in conn.execute(
                        "SELECT classifier_version FROM chunk_parents WHERE memory_id IS NULL"
                    )
                ]
                corpus_atoms.extend(
                    [row["source_uid"], _digest(row["content"])]
                    for row in hydrate(conn.execute(
                        "SELECT * FROM chunk_parents WHERE memory_id IS NULL"
                    ))
                )
                memory_links = read_memory_link_revisions(conn)
                memory_statuses = read_citation_status_keys(conn)
            finally:
                conn.close()
        else:
            parent_versions = []
        preserved = []
        for record in records:
            payload = record.to_dict()
            preserved.append(
                {
                    key: payload.get(key)
                    for key in (
                        "id",
                        "content",
                        "declared_types",
                        "tier_mode",
                        "created_at",
                        "expires_at",
                        "workspace_id",
                        "origin",
                    )
                }
            )
        current = {r.id: r for r in records if r.is_current}
        citation_roots = {
            entry.workspace_id: entry.root_path
            for entry in load_registry_cached().workspaces if entry.root_path
        }
        projection_matches = (
            memory_rows.keys() == current.keys()
            and not (memory_links.keys() | memory_statuses.keys()) - current.keys()
            and all(
                _projection_matches(
                    record, memory_rows.get(record.id), memory_links.get(record.id, {}),
                    memory_statuses.get(record.id, {}), dimensions=dimensions,
                    citation_roots=citation_roots,
                )
                for record in current.values()
            )
        )
        versions = (
            [r.classifier_version for r in records] + [r[3] for r in corpus] + parent_versions
        )
        result = {
            "schema": 1,
            "maintenance_active": read_maintenance_status().active,
            "memory_records": len(records),
            "corpus_chunks": len(corpus),
            "valid_corpus_vectors": valid_corpus_vectors,
            "corpus_parents": len(parent_versions),
            "corpus_atoms": len(corpus_atoms),
            # Compare canonical source atoms independently of passage geometry,
            # vector bytes and row IDs. Re-embedding cannot excuse lost content.
            "corpus_atoms_sha256": _digest(sorted(corpus_atoms)),
            "canonical_sha256": _digest(sorted(preserved, key=lambda r: r["id"])),
            "corpus_content_sha256": _digest(sorted([r[:2] for r in corpus])),
            "corpus_vectors_sha256": _digest(sorted([r[:3] for r in corpus])),
            "memory_vectors_sha256": _digest(
                sorted(
                    [key, hashlib.sha256(row["_embedding"] or b"").hexdigest()]
                    for key, row in memory_rows.items()
                )
            ),
            "embedding_identity": embedding,
            "projection_matches": projection_matches,
            "pending_projection": pending,
            "pending_withdrawals": len(
                IndexQueryWithdrawalJournal(config.index_path).pending(limit=1000000)
            ),
            "classifier_current": bool(versions)
            and not any(needs_facet_restamp(record) for record in records)
            and all(v == classifier.CLASSIFIER_BUNDLE.classifier_version for v in versions),
            "fingerprints": stored_fingerprints_for(config),
            "drift": [rule.name for rule in plan_current(config, verify_stamps=True)],
            "active_profile": profile.active_profile().profile.profile_id,
            "profile_mode": profile.active_profile().profile.mode,
        }
        if probe_models:
            placements = []
            for role in (
                profile.ModelRole.WRITE_CLASSIFICATION,
                profile.ModelRole.BULK_CLASSIFICATION,
            ):
                instance = classifier.load_default(role=role)
                if instance is None:
                    raise RuntimeError("required classifier is unavailable")
                instance.classify(
                    "A verified synthetic mechanism preserves accepted memory during an update."
                )
                wanted = profile.active_profile().profile.placement(role)
                placements.append(
                    {
                        "role": role.value,
                        "expected_provider": wanted.provider,
                        "actual_provider": instance._lead_provider,
                    }
                )
                instance.release()
            result["classifier_placements"] = placements
        return result
    finally:
        if store is not None:
            store.close()
