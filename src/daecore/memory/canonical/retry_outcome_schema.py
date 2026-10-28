"""Encrypted, installation-local outcomes for recognized memory-mutation retries."""
import json

from daecore.evidence_identity import EvidenceKind, sql_reference_check

# The stable operation each memory-changing tool's retry receipts record. A
# receipt names the operation, never the public tool, so renaming a tool changes
# only this map: stored receipts and the store's schema stay as they are.
TOOL_OPERATIONS = {
    'annotate_memory': 'memory.annotate',
    'correct_memory': 'memory.correct',
    'remember': 'memory.remember',
    'revert_correction': 'memory.revert',
    'update_citations': 'memory.citations',
}
MUTATION_TOOLS = frozenset(TOOL_OPERATIONS)
MUTATION_OPERATIONS = frozenset(TOOL_OPERATIONS.values())
RETRY_WINDOW_MS = 60 * 60 * 1000


def canonical_json(value) -> str:
    """The one encoding of retry bindings and saved results."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _hex_digest(column: str) -> str:
    return f"length({column}) = 64 AND {column} NOT GLOB '*[^0-9a-f]*'"


INVOCATIONS_DDL = f"""
CREATE TABLE IF NOT EXISTS mutation_invocations (
    request_digest TEXT NOT NULL PRIMARY KEY CHECK ({_hex_digest('request_digest')}),
    operation TEXT NOT NULL CHECK (operation IN ({','.join(repr(x) for x in sorted(MUTATION_OPERATIONS))})),
    created_ms INTEGER NOT NULL CHECK (typeof(created_ms) = 'integer' AND created_ms >= 0),
    outcome TEXT CHECK (outcome IS NULL OR length(outcome) > 0),
    result_json TEXT CHECK (result_json IS NULL OR COALESCE((
        json_valid(result_json) AND json_type(result_json) = 'object'
        AND json_extract(result_json, '$.ok') = 1
        AND json_extract(result_json, '$.outcome') = outcome
    ), 0)),
    CHECK (outcome IS NOT NULL OR result_json IS NULL)
)
"""

# The encrypted store does not enable SQLite foreign keys. Code that deletes
# an invocation deletes its reference rows first.
INVOCATION_REFERENCES_DDL = f"""
CREATE TABLE IF NOT EXISTS mutation_invocation_references (
    request_digest TEXT NOT NULL REFERENCES mutation_invocations(request_digest),
    record_id TEXT NOT NULL CHECK ({sql_reference_check('record_id', (EvidenceKind.MEMORY, EvidenceKind.IMPORTED))}),
    incarnation_id TEXT NOT NULL CHECK ({_hex_digest('incarnation_id')}),
    revision TEXT NOT NULL CHECK ({_hex_digest('revision')}),
    PRIMARY KEY (request_digest, record_id)
)
"""

INVOCATION_TABLES = {
    'mutation_invocations': INVOCATIONS_DDL,
    'mutation_invocation_references': INVOCATION_REFERENCES_DDL,
}
INVOCATION_INDEX_DDL = (
    'CREATE INDEX IF NOT EXISTS idx_mutation_invocations_created ON mutation_invocations(created_ms)',
    'CREATE INDEX IF NOT EXISTS idx_mutation_invocation_record '
    'ON mutation_invocation_references(record_id, incarnation_id, request_digest)',
)


def redact_invocation_results(connection, record_ids) -> None:
    """Erase every saved identifier in a result that depends on a removed record.

    Retain the opaque request binding and original disposition, so a retry
    can report that it committed without disclosing or reapplying erased data.
    A save's neighbors are candidates, not part of its result: a removed one
    leaves only its own entry. This participates in the caller's canonical
    erasure/disconnect transaction.
    """
    ordered = sorted(set(record_ids))
    for offset in range(0, len(ordered), 400):
        batch = ordered[offset:offset + 400]
        slots = ','.join('?' for _ in batch)
        affected = [row[0] for row in connection.execute(
            'SELECT DISTINCT request_digest FROM mutation_invocation_references '
            f'WHERE record_id IN ({slots})', batch,
        )]
        for digest in affected:
            connection.execute('UPDATE mutation_invocations SET result_json=NULL WHERE request_digest=?', (digest,))
            connection.execute('DELETE FROM mutation_invocation_references WHERE request_digest=?', (digest,))
    erased = set(ordered)
    if not erased:
        return
    for digest, saved in connection.execute(
        'SELECT request_digest, result_json FROM mutation_invocations WHERE result_json LIKE ?',
        ('%"neighbors":%',),
    ).fetchall():
        result = json.loads(saved)
        neighbors = result.get('neighbors')
        if not isinstance(neighbors, list) or erased.isdisjoint(neighbors):
            continue
        if kept := [memory_id for memory_id in neighbors if memory_id not in erased]:
            result['neighbors'] = kept
        else:
            del result['neighbors']
        connection.execute(
            'UPDATE mutation_invocations SET result_json=? WHERE request_digest=?', (canonical_json(result), digest),
        )
