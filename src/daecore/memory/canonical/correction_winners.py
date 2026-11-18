"""Links and first-recorded dates a replacement inherits from the decisions it took part in."""
from __future__ import annotations

import json

from daecore.memory.canonical.correction_row_data import carried_dates
from daecore.memory.policy import canonical_selection_sql
from daecore.time_utils import format_time


def contribution_dates(conn, identities, *, canceled=()):
    """Each requested memory's established dates, keyed by the decision that contributed them."""
    if not identities:
        return {}
    evaluate = carried_dates(conn, canceled=canceled)
    dates = {}
    for identity, correction, frozen in conn.execute("""
        SELECT winner.memory_id, op.public_id, op.carried_date FROM json_each(?) requested
        CROSS JOIN correction_participants winner INDEXED BY idx_correction_participant_memory
              ON winner.memory_id=requested.value AND winner.role='winner'
        JOIN records r ON r.id=winner.memory_id
        JOIN correction_operations op ON op.operation_key=winner.operation_key
        WHERE (winner.incarnation_id IS NULL OR winner.incarnation_id=r.incarnation_id)
          AND op.public_id IS NOT NULL AND NOT EXISTS (
            SELECT 1 FROM correction_cancellations undo WHERE undo.operation_key=op.operation_key)
    """, (json.dumps(sorted(set(identities))),)):
        instant = evaluate(correction, frozen)
        if instant is not None:
            dates.setdefault(identity, {})[correction] = format_time(instant)
    return dates


def dates_changed_by_undo(conn, canceled):
    """Only reachable winners can inherit a change to one of these corrections' dates."""
    reachable = [row[0] for row in conn.execute("""
        WITH RECURSIVE winners(id) AS (
            SELECT w.memory_id FROM json_each(?) seed
            JOIN correction_operations op ON op.public_id=seed.value
            JOIN correction_participants w ON w.operation_key=op.operation_key AND w.role='winner'
            WHERE w.memory_id IS NOT NULL
            UNION
            SELECT w.memory_id FROM winners prior
            CROSS JOIN correction_participants t INDEXED BY idx_correction_participant_memory
                  ON t.memory_id=prior.id AND t.role='target'
            JOIN correction_participants w ON w.operation_key=t.operation_key AND w.role='winner'
            WHERE w.memory_id IS NOT NULL
        ) SELECT id FROM winners ORDER BY id
    """, (json.dumps(sorted(canceled)),))]
    before = contribution_dates(conn, reachable)
    after = contribution_dates(conn, reachable, canceled=canceled)
    return [identity for identity in reachable if before.get(identity) != after.get(identity)]


def _links(conn, identities, *, from_targets=False):
    """Uncanceled, instance-checked pairs, using the index on the requested end of the connection."""
    if not identities:
        return ()
    start, other = ('target', 'winner') if from_targets else ('winner', 'target')
    # Reverse lookup also finds held participants for erasure and dependency checks.
    eligibility, parameters = ('1', ()) if from_targets else canonical_selection_sql({}, alias='t')
    return conn.execute(f"""
        SELECT DISTINCT winner.memory_id, target.memory_id FROM json_each(?) requested
        CROSS JOIN correction_participants {start} INDEXED BY idx_correction_participant_memory
            ON {start}.memory_id=requested.value AND {start}.role='{start}'
        JOIN correction_participants {other} ON {other}.operation_key={start}.operation_key AND {other}.role='{other}'
        JOIN records w ON w.id=winner.memory_id AND (winner.incarnation_id IS NULL OR winner.incarnation_id=w.incarnation_id)
        JOIN record_queries t ON t.id=target.memory_id AND (target.incarnation_id IS NULL OR target.incarnation_id=t.incarnation_id)
        WHERE {eligibility}
          AND NOT EXISTS (SELECT 1 FROM correction_cancellations undo WHERE undo.operation_key=winner.operation_key)
        ORDER BY winner.memory_id,target.memory_id
    """, (json.dumps(sorted(set(identities))), *parameters))


def replacements_of(conn, targets):
    """Records whose correction links name one of the supplied targets, including held records for erasure."""
    return {winner for winner, _ in _links(conn, targets, from_targets=True)}


def winner_facts(conn, identities, *, include_dates=True):
    identities = set(identities)
    dates = contribution_dates(conn, identities) if include_dates else {}
    links = {}
    for winner, target in _links(conn, identities):
        links.setdefault(winner, []).append(target)
    return {identity: (dates.get(identity, {}), links.get(identity, [])) for identity in identities}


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
