"""Content-free readback of synthetic update pipelines in an installed runtime.

Every canonical record and event is reported field by field as a digest, so
the verifier can name exactly which field of which record an update changed
while no stored text leaves this process. Stored rows are also reported by
their bytes, and the installation's restorable identities (generation
pointer, update provenance, profile selection) by digest, because a rollback
restores bytes that loading may normalize.

It also runs inside the release before the candidate, so it may use only names
that both have.
"""

from __future__ import annotations

import hashlib
import json

# Update-state fields that name what is installed; notice timing is left out.
_PROVENANCE = (
    "source_kind", "installed_version", "runtime_target", "source_path", "source_hash",
    "source_revision",
)
# Profile-record fields that are stamps of checks, not the selection itself.
_PROFILE_STAMPS = ("updated_at", "verification", "suspect")
_EMBEDDING_IDENTITY = (
    "schema_version", "embedder_fingerprint", "embed_compat_contract", "corpus_embed_provider",
    "corpus_embed_realization", "query_embed_realization", "geometry_version", "chunking_contract_version",
)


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


def snapshot(*, verify_vectors=True, expected_additions=None):
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.storage.index import model_policy

    config = load_config()
    dimensions = model_policy.infer_embed_dim(config.embedder_model)
    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError:
        store = None
    try:
        records = [] if store is None else store.list_records(include_inactive=True)
        index = _Index((expected_additions or {"passages": ()})["passages"])
        _read_index(config, index, _vector_check(dimensions) if verify_vectors else None)
        result = {
            "schema": 6,
            **_memory_facts(store, records),
            **_index_facts(index),
            "projection_matches": _matches_the_store(index, records, dimensions),
            **_installation_facts(config),
        }
        if expected_additions:
            result["addition_check"] = _addition_check(index)
        return result
    finally:
        if store is not None:
            store.close()


def _memory_facts(store, records):
    """Every stored field of every record and event, superseded records and the full governance history included."""
    events = [] if store is None else store.list_events()
    facts = {
        "memory_records": len(records),
        "memory_events": len(events),
        "records": {record.id: _field_digests(record.to_dict()) for record in records},
        "events": {event.event_id: _field_digests(event.to_dict()) for event in events},
        "event_order_sha256": _digest([event.event_id for event in events]),
        "pending_projection": 0,
        "stored_records": {},
        "stored_events": [],
        "record_holds_sha256": _digest([]),
    }
    if store is None:
        return facts
    # The stored rows themselves, held records included, in history order
    # for events: what a rollback restores, before loading normalizes it.
    raw = store.database._connection()
    return {
        **facts,
        "pending_projection": len(store.database.pending_projection(limit=1000000)),
        "stored_records": {
            row[0]: _raw_digest(row[1]) for row in raw.execute("SELECT id, payload FROM records")
        },
        "stored_events": [
            _raw_digest(row[0]) for row in raw.execute("SELECT payload FROM events ORDER BY rowid")
        ],
        "record_holds_sha256": _digest(sorted(
            list(row) for row in raw.execute(
                "SELECT record_id, payload_sha256, hold_type, reason_code FROM record_holds"
            )
        )),
    }


class _Index:
    """What one search index holds. ``expected`` names the passages that an update may have added."""

    def __init__(self, expected):
        self.expected = expected
        self.passages = []  # id, content digest, vector digest
        self.rows = []  # id, digest of every column but the vector
        self.atoms = []  # source, content digest
        self.added, self.added_atoms = {}, []
        self.valid_vectors = None
        self.memories, self.links, self.statuses = {}, {}, {}
        self.embedding = {}

    def add_passage(self, row):
        atom = [row["source_uid"], _digest(row["content"])]
        self.atoms.append(atom)
        if row["id"] in self.expected:
            self.added_atoms.append(atom)
            self.added[row["id"]] = atom[1]
        # Every column: workspace, path, and metadata too.
        self.rows.append([row["id"], _row_digest({k: v for k, v in row.items() if k != "_embedding"})])
        self.passages.append([row["id"], atom[1], _vector_digest(row)])


def _vector_digest(row):
    return hashlib.sha256(row["_embedding"] or b"").hexdigest()


def _vector_check(dimensions):
    """Whether a stored vector has the current format. The predecessor supplies
    content and identity evidence, and only the candidate is checked against
    this format; keep no old decoder here."""
    import numpy as np

    from daecore.storage.index.vector_encoding import encoded_vector_size, unpack_embedding

    size = encoded_vector_size(dimensions)
    return lambda vector: bool(
        vector is not None and len(vector) == size and np.isfinite(unpack_embedding(vector)).all())


def _read_index(config, index, is_valid):
    """Fill ``index`` from the served one, counting the valid passage vectors when ``is_valid`` can tell them."""
    from daecore.storage.index import connections, metadata
    from daecore.storage.index.citation_reading import read_citation_status_keys
    from daecore.storage.index.pointer import resolve_index_path

    index.valid_vectors = None if is_valid is None else 0
    if not resolve_index_path(config.index_path).exists():
        return
    conn = connections.open_db_readonly(config.index_path, allow_wal=True)
    try:
        index.embedding = {name: metadata.get_meta(conn, name) for name in _EMBEDDING_IDENTITY}
        for row in _index_rows(conn):
            if row["memory_id"] is not None:
                index.memories[row["memory_id"]] = row
                continue
            index.add_passage(row)
            if is_valid is not None:
                index.valid_vectors += is_valid(row["_embedding"])
        # From the table, not a module: the predecessor's modules are laid out as that release left them.
        for memory_id, owner, revision in conn.execute(
            "SELECT memory_id, owner, revision FROM memory_link_owners"
        ):
            index.links.setdefault(str(memory_id), {})[str(owner)] = str(revision)
        index.statuses = read_citation_status_keys(conn)
    finally:
        conn.close()


def _index_rows(conn):
    """Every passage and memory row with its text, and its vector as ``_embedding``."""
    from daecore.storage.index.payloads import hydrate_text_rows, payloads
    from daecore.storage.index.search_atoms import chunk_vector_relation

    cursor = conn.execute(
        "SELECT chunks.*, v.embedding_ref AS _vector FROM chunks "
        f"LEFT JOIN {chunk_vector_relation(conn)} v ON v.rowid=chunks.rowid"
    )
    while batch := cursor.fetchmany(512):
        rows = hydrate_text_rows(conn, batch)
        references = list(dict.fromkeys(row['_vector'] for row in rows if row['_vector'] is not None))
        vectors = dict(zip(references, payloads(conn).read(references), strict=True))
        for row in rows:
            row['_embedding'] = vectors.get(row.pop('_vector'))
            yield row


def _index_facts(index):
    return {
        "corpus_rows_sha256": _digest(sorted(index.rows)),
        "memory_chunks": len(index.memories),
        "corpus_chunks": len(index.passages),
        "valid_corpus_vectors": index.valid_vectors,
        "corpus_atoms": len(index.atoms),
        # Compare canonical source atoms independently of passage geometry,
        # vector bytes and row IDs. Re-embedding cannot excuse lost content.
        "corpus_atoms_sha256": _digest(sorted(index.atoms)),
        "corpus_content_sha256": _digest(sorted(row[:2] for row in index.passages)),
        "corpus_vectors_sha256": _digest(sorted(index.passages)),
        "memory_vectors_sha256": _digest(sorted([key, _vector_digest(row)] for key, row in index.memories.items())),
        "embedding_identity": index.embedding,
    }


def _matches_the_store(index, records, dimensions):
    """Whether the index holds exactly the current memories, each as the store has it."""
    from daecore.memory.index_projection import _projection_matches
    from daecore.workspace.registry import load_registry_cached

    current = {record.id: record for record in records if record.is_current}
    citation_roots = {
        entry.workspace_id: entry.root_path
        for entry in load_registry_cached().workspaces if entry.root_path
    }
    return (
        index.memories.keys() == current.keys()
        and not (index.links.keys() | index.statuses.keys()) - current.keys()
        and all(
            _projection_matches(
                record, index.memories.get(record.id), index.links.get(record.id, {}),
                index.statuses.get(record.id, {}), dimensions=dimensions,
                citation_roots=citation_roots,
            )
            for record in current.values()
        )
    )


def _installation_facts(config):
    """What a rollback restores beside the stored data, and what the installation still has to do."""
    from daecore.daemon.maintenance.status import read_maintenance_status
    from daecore.daemon.update.state import read_pending_update_state, read_update_state
    from daecore.inference import profile
    from daecore.memory.projection_outbox import IndexQueryWithdrawalJournal
    from daecore.paths import home
    from daecore.reconcile import plan_current, stored_fingerprints_for
    from daecore.storage.index.pointer import read_pointer

    pointer = read_pointer(config.index_path)
    selection = profile.load_state_strict()
    active = profile.active_profile().profile
    return {
        "maintenance_active": read_maintenance_status().active,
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
        "pending_withdrawals": len(IndexQueryWithdrawalJournal(config.index_path).pending(limit=1000000)),
        "fingerprints": stored_fingerprints_for(config),
        "drift": [rule.name for rule in plan_current(config)],
        "active_profile": active.profile_id,
        "profile_mode": active.mode,
    }


def _addition_check(index):
    """The expected passages that were added, and the facts of everything that was there before."""
    from collections import Counter

    retained = [row for row in index.passages if row[0] not in index.added]
    # Identical source atoms can occur more than once. Subtract occurrences, not a set of hashes.
    atoms = Counter(map(tuple, index.atoms)) - Counter(map(tuple, index.added_atoms))
    return {
        "added": {"passages": index.added}, "added_atoms": len(index.added_atoms),
        "retained": {
            "corpus_chunks": len(retained),
            "corpus_atoms": atoms.total(), "corpus_atoms_sha256": _digest(sorted(atoms.elements())),
            "corpus_content_sha256": _digest(sorted(row[:2] for row in retained)),
            "corpus_vectors_sha256": _digest(sorted(retained)),
        },
    }
