"""Content-free readback of synthetic update pipelines in an installed runtime.

Every canonical record and event is reported field by field as a digest, so
the verifier can name exactly which field of which record an update changed
while no stored text leaves this process. Stored rows are also reported by
their bytes, and the installation's restorable identities (generation
pointer, update provenance, profile selection) by digest, because a rollback
restores bytes that loading may normalize.
"""

from __future__ import annotations

import hashlib
import json
import time

# Update-state fields that name what is installed; notice timing is left out.
_PROVENANCE = (
    "source_kind", "installed_version", "runtime_target", "source_path", "source_hash",
    "source_revision",
)
# Profile-record fields that are stamps of checks, not the selection itself.
_PROFILE_STAMPS = ("updated_at", "verification", "suspect")


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _field_digests(payload):
    return {key: _digest(value) for key, value in payload.items()}


def _raw_digest(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else bytes(value)).hexdigest()


def _row_digest(row):
    return _digest({
        key: hashlib.sha256(bytes(value)).hexdigest() if isinstance(value, bytes | memoryview) else value
        for key, value in row.items()
    })


def _provenance(state):
    return None if state is None else _digest({key: getattr(state, key) for key in _PROVENANCE})


def _classifier_installed():
    """The recorded choice, read as a file: a predecessor may keep its reader elsewhere."""
    from daecore import paths

    record = paths.home() / 'classifier-installation.json'
    return record.is_file() and json.loads(record.read_text(encoding='utf-8'))['installed'] is True


def snapshot(*, probe_models=False, verify_vectors=True, expected_additions=None):
    from daecore.storage.index.generations import GenerationLeaseHeldError

    # Update starts the daemon before returning. Its initial maintenance can
    # briefly own the generation lease; retry that contention, not other faults.
    deadline = time.monotonic() + 30
    while True:
        try:
            return _snapshot(probe_models=probe_models, verify_vectors=verify_vectors, expected_additions=expected_additions)
        except GenerationLeaseHeldError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)


def _snapshot(*, probe_models, verify_vectors, expected_additions=None):
    from daecore.config import load_config
    from daecore.daemon.maintenance.status import read_maintenance_status
    from daecore.daemon.update.state import read_pending_update_state, read_update_state
    from daecore.inference import profile
    from daecore.memory.index_projection import _projection_matches
    from daecore.memory.projection_outbox import IndexQueryWithdrawalJournal
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.paths import home
    from daecore.reconcile import plan_current, stored_fingerprints_for
    from daecore.storage.index import connections, metadata, model_policy
    from daecore.storage.index.citation_reading import read_citation_status_keys
    from daecore.storage.index.generations import index_exists
    from daecore.storage.index.pointer import read_pointer
    from daecore.workspace.registry import load_registry_cached

    # The predecessor supplies content and identity evidence. Only the candidate
    # is checked against the current vector format; keep no old decoder here.
    if verify_vectors:
        import numpy as np

        from daecore.storage.index.vector_encoding import encoded_vector_size, unpack_embedding

    config = load_config()
    dimensions = model_policy.infer_embed_dim(config.embedder_model)
    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError:
        store = None
    try:
        records = [] if store is None else store.list_records(include_inactive=True)
        events = [] if store is None else store.list_events()
        pending = len(store.database.pending_projection(limit=1000000)) if store else 0
        # The stored rows themselves, held records included, in history order
        # for events: what a rollback restores, before loading normalizes it.
        stored_records, stored_events, holds = {}, [], []
        if store is not None:
            raw = store.database._connection()
            stored_records = {
                row[0]: _raw_digest(row[1]) for row in raw.execute("SELECT id, payload FROM records")
            }
            stored_events = [
                _raw_digest(row[0]) for row in raw.execute("SELECT payload FROM events ORDER BY rowid")
            ]
            holds = sorted(
                list(row) for row in raw.execute(
                    "SELECT record_id, payload_sha256, hold_type, reason_code FROM record_holds"
                )
            )
        corpus = []
        corpus_rows = []
        corpus_parent_rows = []
        parent_rows = []
        corpus_atoms = []
        added_atoms = []
        added = {"passages": {}, "parents": {}}
        expected = expected_additions or added
        valid_corpus_vectors = 0 if verify_vectors else None
        memory_rows = {}
        memory_links = {}
        memory_statuses = {}
        embedding = {}
        if index_exists(config.index_path):
            conn = connections.open_db_readonly(config.index_path, allow_wal=True)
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
                    embedding[name] = metadata.get_meta(conn, name)
                from daecore.storage.index.search_atoms import chunk_vector_relation

                relation = chunk_vector_relation(conn)
                # The verifier reads an explicit installed predecessor before
                # updating it. That runtime owns its inline layout; only the
                # candidate must expose the current shared-payload reader.
                shared = conn.execute("SELECT 1 FROM sqlite_master WHERE name='shared_payloads'").fetchone() is not None
                if verify_vectors or shared:
                    from daecore.storage.index.payloads import hydrate_text_rows, payloads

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
                            # A predecessor's passage under a parent row is not an atom; its parent is.
                            if row.get("parent_id") in (None, row["id"]):
                                atom = [row["source_uid"], _digest(row["content"])]
                                corpus_atoms.append(atom)
                                if row["id"] in expected["passages"]:
                                    added_atoms.append(atom)
                            if row["id"] in expected["passages"]:
                                added["passages"][row["id"]] = _digest(row["content"])
                            # Every column: workspace, path, and metadata too.
                            corpus_rows.append(
                                [row["id"], _row_digest({k: v for k, v in row.items() if k != "_embedding"})]
                            )
                            corpus.append(
                                [
                                    row["id"],
                                    _digest(row["content"]),
                                    hashlib.sha256(row["_embedding"] or b"").hexdigest(),
                                ]
                            )
                # An index from before 2026-12-01, such as the predecessor an update starts from or a rollback
                # restores, keeps an oversized unit whole as a parent row; a current index has none.
                parent_rows = list(hydrate(conn.execute(
                    "SELECT * FROM chunk_parents WHERE memory_id IS NULL"
                ))) if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunk_parents'"
                ).fetchone() else []
                for row in parent_rows:
                    atom = [row["source_uid"], _digest(row["content"])]
                    corpus_atoms.append(atom)
                    if row["id"] in expected["parents"]:
                        added["parents"][row["id"]] = atom[1]
                        added_atoms.append(atom)
                corpus_parent_rows = sorted(_row_digest(row) for row in parent_rows)
                # From the table, not a module: this probe also runs under the predecessor,
                # whose modules are laid out as that release left them.
                for memory_id, owner, revision in conn.execute(
                    "SELECT memory_id, owner, revision FROM memory_link_owners"
                ):
                    memory_links.setdefault(str(memory_id), {})[str(owner)] = str(revision)
                memory_statuses = read_citation_status_keys(conn)
            finally:
                conn.close()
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
        pointer = read_pointer(config.index_path)
        selection = profile.load_state_strict()
        result = {
            "schema": 5,
            "classifier_installed": _classifier_installed(),
            "maintenance_active": read_maintenance_status().active,
            "memory_records": len(records),
            "memory_events": len(events),
            # Every stored field of every record and event, including
            # superseded records and the full governance history.
            "records": {record.id: _field_digests(record.to_dict()) for record in records},
            "events": {event.event_id: _field_digests(event.to_dict()) for event in events},
            "event_order_sha256": _digest([event.event_id for event in events]),
            "stored_records": stored_records,
            "stored_events": stored_events,
            "record_holds_sha256": _digest(holds),
            "corpus_rows_sha256": _digest(sorted(corpus_rows)),
            "corpus_parent_rows_sha256": _digest(corpus_parent_rows),
            "generation_pointer": None if pointer is None else {
                "generation": pointer.generation,
                "file": pointer.path.name,
                "created_at": pointer.created_at,
            },
            "update_state_sha256": _provenance(read_update_state()),
            "pending_update_state_sha256": _provenance(read_pending_update_state()),
            "profile_record_sha256": None if selection is None else _digest({
                key: value for key, value in selection.payload().items() if key not in _PROFILE_STAMPS
            }),
            # Evidence only: a rollback clears it by design.
            "rollback_pointer_present": (home() / "runtime" / "current.rollback").exists(),
            "memory_chunks": len(memory_rows),
            "corpus_chunks": len(corpus),
            "valid_corpus_vectors": valid_corpus_vectors,
            "corpus_parents": len(parent_rows),
            "corpus_atoms": len(corpus_atoms),
            # Compare canonical source atoms independently of passage geometry,
            # vector bytes and row IDs. Re-embedding cannot excuse lost content.
            "corpus_atoms_sha256": _digest(sorted(corpus_atoms)),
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
            "fingerprints": stored_fingerprints_for(config),
            "drift": [rule.name for rule in plan_current(config)],
            "active_profile": profile.active_profile().profile.profile_id,
            "profile_mode": profile.active_profile().profile.mode,
        }
        if probe_models:
            from daecore.inference.roles import classifier

            placements = []
            for role in (profile.ModelRole.BULK_CLASSIFICATION,) if result["classifier_installed"] else ():
                instance = classifier.load_default(role=role)
                if instance is None:
                    raise RuntimeError("the installed classifier is unavailable")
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
        if expected_additions:
            from collections import Counter

            retained = [row for row in corpus if row[0] not in added["passages"]]
            # Identical source atoms can occur more than once. Subtract occurrences, not a set of hashes.
            atoms = Counter(map(tuple, corpus_atoms)) - Counter(map(tuple, added_atoms))
            result["addition_check"] = {
                "added": added, "added_atoms": len(added_atoms),
                "retained": {
                    "corpus_chunks": len(retained), "corpus_parents": len(parent_rows) - len(added["parents"]),
                    "corpus_atoms": atoms.total(), "corpus_atoms_sha256": _digest(sorted(atoms.elements())),
                    "corpus_content_sha256": _digest(sorted(row[:2] for row in retained)),
                    "corpus_vectors_sha256": _digest(sorted(retained)),
                },
            }
        return result
    finally:
        if store is not None:
            store.close()
