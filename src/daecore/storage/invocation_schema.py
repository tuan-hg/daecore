"""Encrypted, installation-local outcomes for caller-keyed memory mutations."""
from daecore.evidence_identity import EvidenceKind, sql_reference_check

MUTATION_TOOLS = frozenset({
    'remember', 'update_citations', 'supersede_memory', 'merge_memories',
    'annotate_memory', 'revert_correction',
})
RETRY_WINDOW_MS = 3 * 24 * 60 * 60 * 1000


def _hex_digest(column: str) -> str:
    return f"length({column}) = 64 AND {column} NOT GLOB '*[^0-9a-f]*'"


INVOCATIONS_DDL = f"""
CREATE TABLE IF NOT EXISTS mutation_invocations (
    key_digest TEXT NOT NULL PRIMARY KEY CHECK ({_hex_digest('key_digest')}),
    intent_digest TEXT NOT NULL CHECK ({_hex_digest('intent_digest')}),
    operation TEXT NOT NULL CHECK (operation IN ({','.join(repr(x) for x in sorted(MUTATION_TOOLS))})),
    created_ms INTEGER NOT NULL CHECK (typeof(created_ms) = 'integer' AND created_ms BETWEEN 0 AND 281474976710655),
    outcome TEXT CHECK (outcome IS NULL OR length(outcome) > 0),
    result_json TEXT CHECK (result_json IS NULL OR COALESCE((
        json_valid(result_json) AND json_type(result_json) = 'object'
        AND json_extract(result_json, '$.ok') = 1
        AND json_extract(result_json, '$.tool') = operation
        AND json_extract(result_json, '$.outcome') = outcome
    ), 0)),
    CHECK (outcome IS NOT NULL OR result_json IS NULL)
)
"""

# The encrypted store does not enable SQLite foreign keys. Code that deletes
# an invocation deletes its reference rows first.
INVOCATION_REFERENCES_DDL = f"""
CREATE TABLE IF NOT EXISTS mutation_invocation_references (
    key_digest TEXT NOT NULL REFERENCES mutation_invocations(key_digest),
    record_id TEXT NOT NULL CHECK ({sql_reference_check('record_id', (EvidenceKind.MEMORY, EvidenceKind.IMPORTED))}),
    incarnation_id TEXT NOT NULL CHECK ({_hex_digest('incarnation_id')}),
    revision TEXT NOT NULL CHECK ({_hex_digest('revision')}),
    PRIMARY KEY (key_digest, record_id)
)
"""

# This watermark governs admission only. It never changes a memory's authored
# dates. Pruning cannot make an expired key reusable after a clock reversal.
INVOCATION_CLOCK_DDL = """
CREATE TABLE IF NOT EXISTS mutation_invocation_clock (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    checked_ms INTEGER NOT NULL CHECK (checked_ms >= 0),
    not_before_ms INTEGER NOT NULL CHECK (not_before_ms >= 0 AND not_before_ms <= checked_ms)
)
"""

INVOCATION_TABLES = {
    'mutation_invocations': INVOCATIONS_DDL,
    'mutation_invocation_references': INVOCATION_REFERENCES_DDL,
    'mutation_invocation_clock': INVOCATION_CLOCK_DDL,
}
INVOCATION_INDEX_DDL = (
    'CREATE INDEX IF NOT EXISTS idx_mutation_invocations_created ON mutation_invocations(created_ms)',
    'CREATE INDEX IF NOT EXISTS idx_mutation_invocation_record '
    'ON mutation_invocation_references(record_id, incarnation_id, key_digest)',
)


def redact_invocation_results(connection, record_ids) -> None:
    """Erase every saved identifier in a result that depends on a removed record.

    Retain the opaque key/intent binding and original disposition, so a retry
    can report that it committed without disclosing or reapplying erased data.
    This participates in the caller's canonical erasure/disconnect transaction.
    """
    ordered = sorted(set(record_ids))
    for offset in range(0, len(ordered), 400):
        batch = ordered[offset:offset + 400]
        slots = ','.join('?' for _ in batch)
        affected = [row[0] for row in connection.execute(
            'SELECT DISTINCT key_digest FROM mutation_invocation_references '
            f'WHERE record_id IN ({slots})', batch,
        )]
        for key in affected:
            connection.execute('UPDATE mutation_invocations SET result_json=NULL WHERE key_digest=?', (key,))
            connection.execute('DELETE FROM mutation_invocation_references WHERE key_digest=?', (key,))
