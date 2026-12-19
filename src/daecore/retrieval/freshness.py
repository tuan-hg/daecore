"""Whether the published index is current: work its ledger still owes, and the document rules and passage
contracts it was built under."""
from __future__ import annotations

import json
from pathlib import Path

from daecore import file_probe
from daecore.config import Config
from daecore.storage.database import DB_ERRORS
from daecore.storage.index import connections, metadata
from daecore.storage.index.errors import SchemaMismatchError


def index_is_stale(config: Config) -> bool:
    """Whether the served ledger records work outstanding. A missing index has its own first-build path."""
    from contextlib import closing

    from daecore.retrieval.workspace_resolution import serving_workspace_ids
    from daecore.storage.index import generations

    if not generations.index_exists(config.index_path):
        return False
    try:
        with closing(connections.open_db_readonly(config.index_path, allow_wal=True, require_current_schema=True)) as conn:
            scopes = (json.dumps(serving_workspace_ids()),)
            if conn.execute('SELECT 1 FROM ledger_workspaces WHERE workspace_id IN (SELECT value FROM json_each(?)) '
                            'AND (sweep_requested > sweep_covered OR policy_owed IS NOT NULL) LIMIT 1', scopes).fetchone():
                return True
            return conn.execute('SELECT 1 FROM ledger_files INDEXED BY ledger_files_pending '
                                'WHERE pending IS NOT NULL AND workspace_id IN (SELECT value FROM json_each(?)) '
                                'LIMIT 1', scopes).fetchone() is not None
    except (OSError, ValueError, SchemaMismatchError, *DB_ERRORS):
        return True


def index_contracts_current(config: Config) -> bool:
    """Whether the served index exists, is not stale, and was cut by this runtime's document rules.

    Passage geometry belongs to the configuration's hard boundary; these are
    the reader, chunking, resolver and keyword rules a release can change. An
    index from before a rule change stays behind until a whole rebuild stamps it.
    """
    from daecore.chunking.contract import CHUNKING_CONTRACT_VERSION
    from daecore.documents.readers import READER_CONTRACT_VERSION
    from daecore.documents.text import RESOLVER_CONTRACT_VERSION
    from daecore.storage.index.lexical import WORD_RULE, WORD_RULE_META
    from daecore.storage.index.pointer import resolve_index_path

    if not file_probe.path_exists(resolve_index_path(Path(config.index_path))):
        return False
    expected = {
        'chunking_contract_version': str(CHUNKING_CONTRACT_VERSION),
        'reader_contract_version': str(READER_CONTRACT_VERSION),
        'resolver_contract_version': str(RESOLVER_CONTRACT_VERSION),
        WORD_RULE_META: WORD_RULE,
    }
    conn = connections.open_db_readonly(str(config.index_path), allow_wal=True)
    try:
        return all(metadata.get_meta(conn, key) == value for key, value in expected.items())
    finally:
        conn.close()


def build_contract_meta_values(geometry) -> dict[str, str]:
    """Contracts a per-file update must share with the index it writes into.

    Passage geometry decides where passages are cut; the resolver contract
    decides what a document's outline and anchors are. These cannot be mixed within one generation,
    so a mismatch needs a whole-index rebuild.
    """
    from daecore.chunking.contract import passage_contract_meta
    from daecore.documents.text import RESOLVER_CONTRACT_VERSION

    return {
        **passage_contract_meta(),
        "passage_counter_sha256": geometry.counter.identity,
        "passage_total_tokens": str(geometry.max_total_tokens),
        "resolver_contract_version": str(RESOLVER_CONTRACT_VERSION),
    }


def _build_contract_meta_mismatches(conn, geometry) -> dict[str, tuple[str | None, str]]:
    expected = build_contract_meta_values(geometry)
    return {
        key: (metadata.get_meta(conn, key), value)
        for key, value in expected.items()
        if metadata.get_meta(conn, key) != value
    }


def first_passage_sizing(conn, expected) -> dict[str, str]:
    """A generation holding memory alone can adopt the size of its first corpus passages."""
    if conn.execute('SELECT 1 FROM ledger_files LIMIT 1').fetchone() or conn.execute(
        'SELECT 1 FROM chunks WHERE memory_id IS NULL LIMIT 1'
    ).fetchone():
        return {}
    return {key: expected[key] for key in ('passage_total_tokens', 'passage_counter_sha256')}


def copy_contract_mismatches(conn, geometry) -> set[str]:
    """Contracts a copy cannot change without re-reading what the generation already serves."""
    mismatches = _build_contract_meta_mismatches(conn, geometry)
    if not mismatches:
        return set()
    return set(mismatches) - first_passage_sizing(conn, build_contract_meta_values(geometry)).keys()
