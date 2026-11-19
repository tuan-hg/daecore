"""Links and first-recorded dates a replacement inherits from the decisions it took part in."""
from __future__ import annotations

import json

from daecore.memory.canonical.correction_rows import carried_onward, recomputed_dates
from daecore.memory.policy import canonical_selection_sql

_STANDING = 'NOT EXISTS (SELECT 1 FROM correction_cancellations fact_undo WHERE fact_undo.operation_key=fact_slot.operation_key)'


def fact_columns(memory: str, *, include_dates: bool = True) -> str:
    """Two SQL columns for the memory whose id the expression ``memory`` gives: ``inherited_dates``, the dates
    its standing corrections carry onto it, by correction, and ``replaced_ids``, the memories they replaced.

    A statement that selects them beside the memory's own row reads all of it from one snapshot. It opens no
    transaction of its own, so it stays safe on a connection that other threads are using. A correction stores
    the date it carries, so each column is one indexed read whatever history lies behind the memory.
    """
    eligible, _no_parameters = canonical_selection_sql({}, alias='fact_target')
    own = ('JOIN records fact_own ON fact_own.id=fact_slot.memory_id'
           ' AND (fact_slot.incarnation_id IS NULL OR fact_slot.incarnation_id=fact_own.incarnation_id)')
    dates = 'NULL' if not include_dates else f"""(
        SELECT json_group_object(fact_op.public_id, fact_op.carried_date)
        FROM correction_participants fact_slot INDEXED BY idx_correction_participant_memory {own}
        JOIN correction_operations fact_op ON fact_op.operation_key=fact_slot.operation_key
        WHERE fact_slot.memory_id={memory} AND fact_slot.role='winner'
          AND fact_op.public_id IS NOT NULL AND fact_op.carried_date IS NOT NULL AND {_STANDING})"""
    links = f"""(
        SELECT json_group_array(DISTINCT fact_other.memory_id)
        FROM correction_participants fact_slot INDEXED BY idx_correction_participant_memory {own}
        JOIN correction_participants fact_other
             ON fact_other.operation_key=fact_slot.operation_key AND fact_other.role='target'
        JOIN record_queries fact_target ON fact_target.id=fact_other.memory_id
             AND (fact_other.incarnation_id IS NULL OR fact_other.incarnation_id=fact_target.incarnation_id)
        WHERE fact_slot.memory_id={memory} AND fact_slot.role='winner' AND {eligible} AND {_STANDING})"""
    return f'{dates} AS inherited_dates, {links} AS replaced_ids'


def read_facts(inherited_dates, replaced_ids):
    """One row's ``fact_columns`` values as a memory carries them: its dates by correction, and what it
    replaced in id order."""
    return (json.loads(inherited_dates) if inherited_dates else {}), sorted(json.loads(replaced_ids))


def winner_facts(conn, identities, *, include_dates=True):
    """Each requested memory's inherited dates and the memories it replaced, read in one statement."""
    identities = sorted(set(identities))
    if not identities:
        return {}
    rows = conn.execute(
        f'SELECT requested.value, {fact_columns("requested.value", include_dates=include_dates)}'
        ' FROM json_each(?) requested', (json.dumps(identities),))
    return {identity: read_facts(dates, links) for identity, dates, links in rows}

def dates_changed_by_undo(conn, canceled):
    """The replacements whose dates undoing these corrections changes: their own, which lose a contribution,
    and those of later corrections that carried a date on from them."""
    canceled = sorted(canceled)
    changed = {row[0] for row in conn.execute("""
        SELECT w.memory_id FROM json_each(?) seed
        JOIN correction_operations op ON op.public_id=seed.value AND op.carried_date IS NOT NULL
        JOIN correction_participants w ON w.operation_key=op.operation_key AND w.role='winner'
        WHERE w.memory_id IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM correction_cancellations undo WHERE undo.operation_key=op.operation_key)
        """, (json.dumps(canceled),))}
    later = carried_onward(conn, canceled)
    for (winner, _key, stored), value in zip(later, recomputed_dates(conn, later, canceled=canceled), strict=True):
        if value != stored and winner is not None:
            changed.add(winner)
    return sorted(changed)


def replacements_of(conn, targets):
    """Records whose standing corrections replaced one of the supplied targets, including held records, which
    erasure and dependency checks must also find."""
    targets = sorted(set(targets))
    if not targets:
        return set()
    return {row[0] for row in conn.execute("""
        SELECT DISTINCT winner.memory_id FROM json_each(?) requested
        CROSS JOIN correction_participants target INDEXED BY idx_correction_participant_memory
            ON target.memory_id=requested.value AND target.role='target'
        JOIN correction_participants winner ON winner.operation_key=target.operation_key AND winner.role='winner'
        JOIN records w ON w.id=winner.memory_id AND (winner.incarnation_id IS NULL OR winner.incarnation_id=w.incarnation_id)
        JOIN record_queries t ON t.id=target.memory_id AND (target.incarnation_id IS NULL OR target.incarnation_id=t.incarnation_id)
        WHERE NOT EXISTS (SELECT 1 FROM correction_cancellations undo WHERE undo.operation_key=winner.operation_key)
    """, (json.dumps(targets),))}

def capture(conn, identities, *, include_dates=True):
    """Read facts and revisions before a correction write, including affected downstream replacements."""
    facts = winner_facts(conn, identities, include_dates=include_dates)
    return {identity: (revision, facts[identity]) for identity, revision in conn.execute(
        'SELECT id,state_revision FROM records WHERE id IN (SELECT value FROM json_each(?))',
        (json.dumps(list(facts)),))}


def publish(conn, before, *, include_dates=True):
    """Invalidate a changed replacement once, even when only its derived links or dates changed."""
    from daecore.memory.canonical import _rows
    from daecore.memory.canonical._revisions import advance_record

    facts = winner_facts(conn, before, include_dates=include_dates)
    for identity, revision in conn.execute(
        'SELECT id,state_revision FROM records WHERE id IN (SELECT value FROM json_each(?))',
        (json.dumps(list(before)),)).fetchall():
        previous_revision, previous = before[identity]
        if previous != facts[identity] and revision == previous_revision:
            advance_record(conn, identity)
            _rows.advance_record_revision(conn)
            # A held memory already owes withdrawal and cannot be republished.
            if conn.execute('SELECT 1 FROM record_holds WHERE record_id=?', (identity,)).fetchone() is None:
                _rows.enqueue_projection(conn, identity, 'upsert')
