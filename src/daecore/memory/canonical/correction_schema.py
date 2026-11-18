"""The stored record of every correction, readoption and undo: one row per operation, one per memory involved.

These tables state each decision once. A memory's retirement fields and the correction entries in its timeline
are what the decisions produce; the tables are what those outputs are derived from. A value the history never
established is stored as such (an ``unknown`` state, an unestablished ordinal), never as a NULL that could also
mean "does not apply".

Order follows the store's one append order: an operation or undo sits at its first entry's ``events`` rowid with
step 0; one that wrote no entry sits after the last rowid ever allocated at its point of writing, with a step
counting within that rowid. Positions are compared as pairs and stay numeric when their entry is erased.
"""
from daecore.evidence_identity import EvidenceKind, sql_reference_check
from daecore.memory.canonical.store_schema import durable_reference_index_ddl

_EVENT = EvidenceKind.EVENT


def _json(column: str, kind: str, *, nullable: bool = False) -> str:
    valid = f"json_valid({column}) AND json_type({column}) = '{kind}'"
    return f'{column} TEXT CHECK ({column} IS NULL OR ({valid}))' if nullable else f'{column} TEXT NOT NULL CHECK ({valid})'


def _instance(column: str) -> str:
    return f"length({column}) = 64 AND {column} NOT GLOB '*[^0-9a-f]*'"


_DISPOSITIONS = "'none', 'created', 'reused_current', 'reopened_retired', 'unknown', 'erased'"


def _position(*, established: bool) -> str:
    """The append position pair; an operation converted from history whose order was never kept has none."""
    def column(name):
        valid = f"typeof({name}) = 'integer' AND {name} >= 0"
        return f'{name} INTEGER NOT NULL CHECK ({valid})' if established else (
            f'{name} INTEGER CHECK ({name} IS NULL OR ({valid}))')
    pair = f'{column("anchor_rowid")},\n    {column("anchor_step")}'
    return pair if established else pair + ',\n    CHECK ((anchor_rowid IS NULL) = (anchor_step IS NULL))'

CORRECTION_TABLES = {
    # ``description`` is the state of the decision's description in these rows: ``kept``, ``erased`` when older
    # history lost it to forgetting, or ``unknown`` for history written before corrections were described. It is
    # not the state of any timeline entry: forgetting the memory whose entry once held the description leaves it
    # kept. Without it, the decision's author and incoming evidence are not established; its time and reason are
    # stored whenever other evidence keeps them, such as each retired target's own entry in older history.
    # ``inventory`` says whether every target the decision had is established, each as a slot, erased or not: a
    # description establishes it, and so can a merge's record on the replacement it created. A correction's public
    # id is a correction id and a readoption's is its entry's id; a decision whose kind is no longer established
    # keeps its correction id when one is known. ``carried_date`` is the first-recorded date
    # the operation carried onto its replacement, stored only once the participants' captured dates no longer
    # establish it.
    'correction_operations': f"""CREATE TABLE IF NOT EXISTS correction_operations (
    operation_key INTEGER PRIMARY KEY CHECK (operation_key > 0),
    public_id TEXT UNIQUE,
    kind TEXT NOT NULL CHECK (kind IN ('replace', 'merge', 'retire', 'readopt', 'unknown', 'abandon')),
    description TEXT NOT NULL CHECK (description IN ('kept', 'erased', 'unknown', 'none')),
    inventory TEXT NOT NULL CHECK (inventory IN ('known', 'unknown', 'none')),
    decision_at TEXT,
    reason TEXT,
    {_json('attribution', 'object')},
    disposition TEXT NOT NULL CHECK (disposition IN ({_DISPOSITIONS})),
    anchor_event_id TEXT CHECK (anchor_event_id IS NULL OR ({sql_reference_check('anchor_event_id', _EVENT)})),
    {_json('incoming_before', 'array', nullable=True)},
    {_json('assertion', 'object', nullable=True)},
    carried_date TEXT,
    {_position(established=False)},
    CHECK (public_id IS NULL OR CASE WHEN kind = 'readopt' THEN ({sql_reference_check('public_id', _EVENT)})
                                     ELSE ({sql_reference_check('public_id', EvidenceKind.CORRECTION)}) END),
    CHECK (kind IN ('unknown', 'abandon') OR public_id IS NOT NULL),
    CHECK ((kind = 'abandon') = (description = 'none') AND (kind = 'abandon') = (inventory = 'none')),
    CHECK (kind != 'abandon' OR (public_id IS NULL AND decision_at IS NULL AND reason IS NULL
           AND disposition = 'none' AND carried_date IS NULL AND anchor_rowid IS NOT NULL AND anchor_step > 0)),
    CHECK ((kind = 'readopt') = (assertion IS NOT NULL)),
    CHECK (kind != 'readopt' OR (description = 'kept' AND anchor_event_id IS NULL AND incoming_before IS NULL)),
    CHECK (kind IN ('readopt', 'unknown') OR (description = 'kept') = (anchor_event_id IS NOT NULL)),
    CHECK (description = 'kept' OR (attribution = '{{}}' AND incoming_before IS NULL)),
    CHECK (description != 'kept' OR inventory = 'known')
)""",
    # One row per memory involved, in a slot of its own. ``ordinal`` is its place in the operation's ordered
    # participants; a target slot forgetting emptied in older history, whose place was not kept, has none and
    # counts only as a forgotten target. ``undo_entry_id`` is the entry the operation's undo wrote for this
    # memory; older undos chose these ids freely, so they are stored rather than derived. ``route_evidence`` is the
    # route recorded for the period a target's operation closed when the operation itself cannot establish it; it
    # closes nothing and has no position.
    'correction_participants': f"""CREATE TABLE IF NOT EXISTS correction_participants (
    operation_key INTEGER NOT NULL REFERENCES correction_operations(operation_key),
    slot_key INTEGER NOT NULL CHECK (typeof(slot_key) = 'integer' AND slot_key >= 0),
    role TEXT NOT NULL CHECK (role IN ('target', 'winner', 'path', 'staged')),
    ordinal INTEGER CHECK (ordinal IS NULL OR (typeof(ordinal) = 'integer' AND ordinal >= 0)),
    identity_state TEXT NOT NULL CHECK (identity_state IN ('known', 'unknown', 'erased')),
    memory_id TEXT CHECK (memory_id IS NULL OR ({sql_reference_check('memory_id', EvidenceKind.MEMORY)})),
    instance_state TEXT NOT NULL CHECK (instance_state IN ('known', 'unknown', 'erased')),
    incarnation_id TEXT CHECK (incarnation_id IS NULL OR ({_instance('incarnation_id')})),
    preimage TEXT CHECK (preimage IS NULL OR json_valid(preimage)),
    entry_id TEXT CHECK (entry_id IS NULL OR ({sql_reference_check('entry_id', _EVENT)})),
    undo_entry_id TEXT CHECK (undo_entry_id IS NULL OR ({sql_reference_check('undo_entry_id', _EVENT)})),
    {_json('route_evidence', 'object', nullable=True)},
    PRIMARY KEY (operation_key, slot_key),
    CHECK ((identity_state = 'known') = (memory_id IS NOT NULL)),
    CHECK ((instance_state = 'known') = (incarnation_id IS NOT NULL)),
    CHECK (identity_state != 'erased' OR (instance_state = 'erased' AND preimage IS NULL AND entry_id IS NULL
                                          AND undo_entry_id IS NULL AND route_evidence IS NULL)),
    CHECK (ordinal IS NOT NULL OR (role = 'target' AND identity_state = 'erased')),
    CHECK (role IN ('target', 'winner') OR route_evidence IS NULL)
) WITHOUT ROWID""",
    # One row per applied undo. A pending undo exists only in the erasure ledger until its inverse is written.
    # ``commitment`` binds it to the sealed undo decision; an undo from before decisions were sealed has none.
    'correction_cancellations': f"""CREATE TABLE IF NOT EXISTS correction_cancellations (
    cancellation_key INTEGER PRIMARY KEY,
    operation_key INTEGER NOT NULL UNIQUE REFERENCES correction_operations(operation_key),
    commitment TEXT CHECK (commitment IS NULL OR ({_instance('commitment')})),
    decided_at TEXT NOT NULL,
    {_json('attribution', 'object')},
    {_position(established=True)}
)""",
    # The effect entries an operation owns on its replacement, in owned order, and the compensating entries an
    # undo wrote. Each entry has exactly one owner; what it changed stays in the entry itself.
    'correction_effects': f"""CREATE TABLE IF NOT EXISTS correction_effects (
    effect_id TEXT PRIMARY KEY CHECK ({sql_reference_check('effect_id', _EVENT)}),
    operation_key INTEGER REFERENCES correction_operations(operation_key),
    cancellation_key INTEGER REFERENCES correction_cancellations(cancellation_key),
    ordinal INTEGER NOT NULL CHECK (typeof(ordinal) = 'integer' AND ordinal >= 0),
    CHECK ((operation_key IS NULL) != (cancellation_key IS NULL))
) WITHOUT ROWID""",
    # The memories each decision names, in the form of the store's reference index that also holds decisions,
    # under each decision's operation key. It is kept under its own name until that form replaces the index.
    # Like that index it holds nothing of its own: every row can be rebuilt from the decisions' rows.
    'correction_reference_index': durable_reference_index_ddl('correction_reference_index', decisions=True),
}

CORRECTION_INDEXES = (
    'CREATE UNIQUE INDEX IF NOT EXISTS idx_correction_participant_order '
    'ON correction_participants(operation_key, ordinal) WHERE ordinal IS NOT NULL',
    'CREATE INDEX IF NOT EXISTS idx_correction_participant_memory '
    'ON correction_participants(memory_id, incarnation_id) WHERE memory_id IS NOT NULL',
    'CREATE UNIQUE INDEX IF NOT EXISTS idx_abandoned_staging '
    "ON correction_participants(memory_id, incarnation_id) WHERE role='staged'",
    'CREATE UNIQUE INDEX IF NOT EXISTS idx_correction_retirement_entries '
    'ON correction_participants(entry_id) WHERE entry_id IS NOT NULL',
    'CREATE UNIQUE INDEX IF NOT EXISTS idx_correction_undo_entries '
    'ON correction_participants(undo_entry_id) WHERE undo_entry_id IS NOT NULL',
    'CREATE UNIQUE INDEX IF NOT EXISTS idx_correction_operation_effects '
    'ON correction_effects(operation_key, ordinal) WHERE operation_key IS NOT NULL',
    'CREATE UNIQUE INDEX IF NOT EXISTS idx_correction_cancellation_effects '
    'ON correction_effects(cancellation_key, ordinal) WHERE cancellation_key IS NOT NULL',
    'CREATE INDEX IF NOT EXISTS idx_correction_reference_target '
    'ON correction_reference_index(target_id, owner_kind, owner_id)',
    'CREATE INDEX IF NOT EXISTS idx_correction_reference_instance '
    "ON correction_reference_index(target_id, target_incarnation_id, owner_kind, owner_id) WHERE owner='succession'",
)

__all__ = ['CORRECTION_INDEXES', 'CORRECTION_TABLES']
