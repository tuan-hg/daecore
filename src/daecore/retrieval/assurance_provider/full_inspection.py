"""Doctor's full inspection of the served index: every stored part, how they agree, and whether searches find them.

It loads the build and parser code, which the periodic monitor does without.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from daecore.retrieval.assurance_provider.inspection import (
    RetrievalInspection,
    inspect_served,
    settings_faults,
)
from daecore.retrieval.assurance_provider.search_probe import probe_search
from daecore.retrieval.build import candidate_seal, state
from daecore.retrieval.searcher import index_fault
from daecore.retrieval.workspace_withdrawal import leftover_removals
from daecore.sqlite_identity import require_database_integrity
from daecore.storage.index import (
    errors,
    file_ledger,
    lexical,
    model_policy,
    payloads,
    profiles,
    search_atoms,
)

_TOTALS = {
    'chunk_count': "SELECT COUNT(*) FROM chunks",
    'source_count': "SELECT COUNT(DISTINCT source) FROM chunks",
    'ledger_workspaces': "SELECT COUNT(*) FROM ledger_workspaces",
    'workspace_ledger_faults': (
        "SELECT COUNT(DISTINCT f.workspace_id) FROM ledger_files f "
        "LEFT JOIN ledger_workspaces w USING (workspace_id) WHERE w.workspace_id IS NULL"),
}


def inspect_retrieval_generation_full(config: Any, master_key: bytes) -> RetrievalInspection:
    """Seal publication, source coverage, and both retrieval execution lanes."""
    return inspect_served(config, master_key, _look_everywhere)


def _look_everywhere(config: Any, snapshot: Any, connection: Any) -> RetrievalInspection:
    generation = snapshot.generation
    require_database_integrity(connection)
    index_faults = int(index_fault(connection, config.embedder_model) is not None)
    try:
        # The deep checks need the current layout at the installed vector
        # width. Vectors of another model are the fault counted above and
        # leave every other check running.
        profiles.verify_schema(connection, embed_dim=model_policy.infer_embed_dim(config.embedder_model))
    except errors.SchemaMismatchError:
        return RetrievalInspection(present=True, generation=generation, index_faults=1)
    counts = {name: int(connection.execute(query).fetchone()[0]) for name, query in _TOTALS.items()}
    keyword_faults = _refuses(lexical.verify_integrity, connection)
    payload_faults = _refuses(payloads.verify_payloads, connection)
    against_settings = settings_faults(config, connection)
    fts_faults = keyword_faults + len(search_atoms.search_integrity_faults(connection))
    source_faults = _source_coverage_faults(connection)
    probes, probe_faults = probe_search(connection)
    return RetrievalInspection(
        present=True, generation=generation, leftovers=leftover_removals(config, connection, named=True), **counts, **against_settings,
        fts_faults=fts_faults, payload_faults=payload_faults, source_coverage_faults=source_faults,
        functional_probes=probes, functional_probe_faults=probe_faults,
        publication_faults=int(generation is None) + _handoff_faults(connection), index_faults=index_faults)


def _refuses(verify: Callable[[Any], object], connection: Any) -> int:
    try:
        verify(connection)
    except errors.SchemaMismatchError:
        return 1
    return 0


def _source_coverage_faults(connection: Any) -> int:
    """Each file whose searchable passages disagree with its ledger row counts once."""
    return sum(1 for _ in file_ledger.passage_faults(connection))


def _handoff_faults(connection: Any) -> int:
    """Whether the switch to this generation still has work to finish, or lost the record of it."""
    try:
        handoff = state.read_ledger_handoff(connection)
        receipt = candidate_seal.read_finalized_build_receipt(connection)
    except state.BuildStateIntegrityError:
        return 1
    if handoff is not None:
        return int(handoff.phase != state.HANDOFF_COMPLETE or receipt is not None)
    return int(receipt is not None and receipt.handoff_sha256 is not None)


__all__ = ['inspect_retrieval_generation_full']
