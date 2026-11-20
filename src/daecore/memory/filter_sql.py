"""The SQL of a compiled selection over the canonical memory tables: which records it holds, and the
contributions, sizes and labels it reads to decide."""
from __future__ import annotations

import json
import string
from collections.abc import Iterable
from typing import Any

from daecore import read_vocabulary as vocabulary
from daecore.classifier.labels import label_expressions, scored_sql, strong_facet_sql
from daecore.memory.canonical.correction_reads import (
    RETIREMENT_KINDS,
    contribution_metadata_sql,
    retirement_sql,
)
from daecore.memory.canonical.query_projection import padded_time_sql
from daecore.memory.filtering import FilterError, Filters, requires_labels
from daecore.memory.records.authoring import model_key, model_key_sql

# Contributions a retained event records, by the public action naming them.
EVENT_ACTIONS: dict[str, tuple[str, ...]] = {
    'created': ('created',),
    'reaffirmed': ('reaffirmed',),
    'readopted': ('readopted',),
    'reinforced': ('reinforced',),
    'corrected': ('superseded',),
    'reverted': ('correction_reverted',),
    'cited': ('citations_changed',),
}

# A note keeps no history, so this action matches a memory's current notes by
# their last writer and write time; a withdrawn note no longer counts.
NOTE_ACTION = 'annotated'

if set(vocabulary.CONTRIBUTION_ACTIONS) != {*EVENT_ACTIONS, NOTE_ACTION}:
    raise RuntimeError('every contribution action needs the events that record it')
if set(vocabulary.RETIRED_HOW) != {*RETIREMENT_KINDS, vocabulary.INAPPLICABLE}:
    raise RuntimeError('every way a memory is retired needs the retained decision that names it')

EVENT_TYPE_ACTION = {
    event_type: action for action, event_types in EVENT_ACTIONS.items() for event_type in event_types
}

# What ends a word of a client name: a space or an ASCII punctuation mark. A name of one word also matches a
# stored name whose first word it is, so codex finds codex-mcp-client and cursor finds cursor-vscode.
_WORD_ENDS = ' ' + string.punctuation
# The attribution fields of a contribution event ``e`` and of a note ``n``.
_EVENT_FIELD = "json_extract(e.payload, '$.metadata.{key}')"
_NOTE_FIELD = "CASE WHEN n.type = 'object' THEN json_extract(n.value, '$.{key}') END"


def note_rows(payload: str) -> str:
    """Each current note of the record whose payload is ``payload``, as ``n``.

    A payload that is not JSON has no notes, and a note that is not an object
    has no fields, so a damaged held row cannot fail a read that scans every
    record.
    """
    from daecore.memory.records.contracts import ANNOTATIONS_KEY

    return f"json_each(CASE WHEN json_valid({payload}) THEN {payload} END, '$.metadata.{ANNOTATIONS_KEY}') n"


def note_field(key: str) -> str:
    """One stored field of the note ``n``: client, model or at."""
    return _NOTE_FIELD.format(key=key)


def range_sql(expression: str, bounds: tuple[int | None, int | None]) -> tuple[str, list[int]]:
    """SQL testing that ``expression`` falls in an inclusive range, with its parameters."""
    clauses, params = [], []
    for operator, bound in (('>=', bounds[0]), ('<=', bounds[1])):
        if bound is not None:
            clauses.append(f'{expression} {operator} ?')
            params.append(bound)
    return ' AND '.join(clauses), params


def workspace_origin_sql() -> str:
    """Attribution over a canonical payload named rec, with the selected origin ids bound as JSON."""
    return ("(json_extract(rec.payload, '$.workspace_id') IN (SELECT value FROM json_each(?)) OR EXISTS ("
            "SELECT 1 FROM json_each(rec.payload, '$.metadata.corroboration_origins') o "
            "WHERE o.type = 'text' AND o.value IN (SELECT value FROM json_each(?))))")


def retained_origin_exists(connection, workspace_id: str) -> bool:
    return connection.execute(
        "WITH origins AS (SELECT CASE WHEN json_valid(payload) THEN payload ELSE '{}' END AS payload "
        "FROM records) SELECT 1 FROM origins rec WHERE " + workspace_origin_sql() + ' LIMIT 1',
        (json.dumps([workspace_id]),) * 2,
    ).fetchone() is not None


def _attribution_sql(field: str, predicate: dict[str, Any]) -> tuple[list[str], list[Any]]:
    """Match ``predicate``'s client and model against ``field``, formatted with each key."""
    clauses: list[str] = []
    params: list[Any] = []
    for key in ('client', 'model'):
        if key not in predicate:
            continue
        expression = field.format(key=key)
        if predicate[key] is None:
            clauses.append(f'{expression} IS NULL')
        elif key == 'model':
            # One model declared in several spellings is one model.
            clauses.append(f'{model_key_sql(expression)} = ?')
            params.append(model_key(predicate[key]))
        elif not predicate.get('exact') and _one_word(name := predicate[key]):
            # The stored name itself, or a stored name whose first word it is. A client stored as a
            # number or a flag is never text, so it never begins with a name.
            clauses.append(f"({expression} = ? OR (typeof({expression}) = 'text' AND length({expression}) > ? "
                           f'AND substr({expression}, 1, ?) = ? AND instr(?, substr({expression}, ? + 1, 1)) > 0))')
            params.extend((name, len(name), len(name), name, _WORD_ENDS, len(name)))
        else:
            clauses.append(f'{expression} = ?')
            params.append(predicate[key])
    return clauses, params


def _one_word(name: str) -> bool:
    """Whether a client name is one word: no space and no ASCII punctuation mark in it."""
    return not any(character in _WORD_ENDS or character.isspace() for character in name)


def label_filter_sql(filters: Filters, *, input_expr: str, contract: str | None,
                     database: str = 'main') -> tuple[list[str], list[Any]]:
    """Current-contract predicates over an exact input, including an absent label.

    The caller proves the label store is readable before executing this SQL.
    A missing label is unscored; an unavailable classifier is not a negative match.
    """
    if database not in ('main', 'canonical_memory'):
        raise ValueError('unknown canonical memory database')
    if requires_labels(filters) and contract is None:
        raise FilterError('labels_unavailable', 'classifier labels are unavailable; no classifier is staged')
    clauses, params = [], []

    def exists(predicate, values):
        params.extend((contract, *values))
        return (f'EXISTS (SELECT 1 FROM {database}.facet_labels label '
                f'WHERE label.input_digest = {input_expr} AND label.contract = ? AND {predicate})')

    if filters.label is not None:
        if filters.strict:
            predicate, values = strong_facet_sql(filters.label, **label_expressions())
        else:
            predicate, values = ('EXISTS (SELECT 1 FROM json_each(label.content_types) ct WHERE ct.value = ?)',
                                 [filters.label])
        clauses.append(exists(predicate, values))
    if filters.scored is not None:
        scored = exists(*scored_sql(**label_expressions()))
        clauses.append(scored if filters.scored else f'NOT {scored}')
    return clauses, params


# A stored JSON constant as Python reads it, so a frame stored as true is never the number 1.
_JSON_CONSTANTS = {'true': True, 'false': False, 'null': None}
_MEMORY_SIZE = 'daecore_memory_size'


def stored_frame(kind: str | None, value: Any) -> Any:
    """A mirrored frame as record validation reads it, from its stored JSON type and value; absent is 0."""
    return 0 if kind is None else _JSON_CONSTANTS.get(kind, value)


def memory_size_sql() -> str:
    """The length in characters of the text of record ``rec`` after any frame its source added.

    It is null when the stored frame is one the record's reader refuses, so no
    size is guessed for a record that cannot be read. SQLite's own length
    stops at a NUL character, and so does the text the database driver hands
    a Python function, so the text goes to :func:`read_memory_size`'s
    function as its bytes.
    """
    from daecore.memory.records.origin_rights import HEADER_LENGTH_KEY

    frame = f"'$.metadata.{HEADER_LENGTH_KEY}'"
    return (f'{_MEMORY_SIZE}(rec.origin, CAST(rec.content AS BLOB), '
            f'json_type(rec.payload, {frame}), json_extract(rec.payload, {frame}))')


def read_memory_size(conn) -> None:
    """Let ``conn`` run :func:`memory_size_sql`. The function holds no state, so it stays registered."""
    from daecore.memory.records.origin_rights import frame_length

    def size(origin, stored, frame_type, frame_value):
        try:
            content = bytes(stored).decode('utf-8')
            return len(content) - frame_length(origin, content, stored_frame(frame_type, frame_value))
        except (TypeError, ValueError):
            return None

    conn.create_function(_MEMORY_SIZE, 4, size, deterministic=True)


# The SQL form of ``revision_is_current`` over the compact projection ``r``.
_CURRENT_SQL = 'r.invalid_at IS NULL AND r.superseded_by IS NULL AND r.pending_winner_for IS NULL'
# A memory that follows its lifecycle deadlines: owned and current. Mirrored
# records have none and a retired memory keeps ones it no longer follows, so
# attention and tier are inapplicable to both.
_LIVE_SQL = f"rec.origin = 'authored' AND rec.dormant_at IS NOT NULL AND rec.tier_mode IS NOT NULL AND {_CURRENT_SQL}"


def retired_how_sql(*, database: str = 'main') -> str:
    """How the record of projection row ``r`` ended; a current one has no retirement."""
    return f"CASE WHEN {_CURRENT_SQL} THEN '{vocabulary.INAPPLICABLE}' ELSE {retirement_sql(database=database)} END"


class _Where:
    """Conditions that must all hold, with their parameters in the order the SQL reads them."""

    def __init__(self) -> None:
        self.clauses: list[str] = []
        self.params: list[Any] = []

    def add(self, clause: str, params: Iterable[Any] = ()) -> None:
        self.clauses.append(clause)
        self.params.extend(params)

    def sql(self) -> tuple[str, list[Any]]:
        return ' AND '.join(self.clauses), self.params


def memory_filter_sql(filters: Filters, *, now_text: str, database: str = 'main',
                      contract: str | None = None) -> tuple[str, list[Any]]:
    """Match a captured view's metadata; the caller supplies visibility or erasure eligibility.

    ``r`` carries indexed identity, revision and recorded time, and ``rec`` carries
    canonical fields. Erasure derives r directly from records so quarantined rows
    without serving projections remain selectable. Links need a paired index and
    belong to the serving adapter, never the erasure population.
    """
    if database not in ('main', 'canonical_memory'):
        raise ValueError('unknown canonical memory database')
    where = _Where()
    _kinds_and_state(where, filters)
    _recorded_days(where, filters)
    _labels(where, filters, database, contract)
    _origin(where, filters)
    _retirement(where, filters, database)
    _lifecycle(where, filters, now_text)
    _tier(where, filters, now_text)
    _numbers(where, filters)
    _authors(where, filters, database)
    return where.sql()


def _kinds_and_state(where: _Where, filters: Filters) -> None:
    # The compact query projection mirrors origin and retirement, so these
    # filters read no record rows; only the page's records are read whole.
    prefixes = [prefix for prefix in filters.lanes if prefix in vocabulary.MEMORY]
    origins = {'mem_': 'authored', 'imp_': 'imported'}
    where.add('r.origin IN (' + ','.join('?' for _ in prefixes) + ')', (origins[prefix] for prefix in prefixes))
    if filters.state == 'current':
        where.add(_CURRENT_SQL)
    elif filters.state == 'retired':
        where.add(f'NOT ({_CURRENT_SQL})')


def _recorded_days(where: _Where, filters: Filters) -> None:
    if filters.dated is False:
        # Every memory is dated by when it was saved or written.
        where.add('0')
    if filters.recorded is not None:
        # A memory's timeline is always an instant, so its spans alone decide.
        where.add(*filters.recorded.sql('r.timeline_at'))


def _labels(where: _Where, filters: Filters, database: str, contract: str | None) -> None:
    clauses, params = label_filter_sql(
        filters, input_expr='rec.classifier_input_digest', contract=contract, database=database)
    where.clauses.extend(clauses)
    where.params.extend(params)


def _origin(where: _Where, filters: Filters) -> None:
    if filters.source_provider is not None:
        # Only an import names the tool it came from; the read holds no other kind.
        where.add("json_extract(rec.payload, '$.metadata._daecore_source_kind') = ?", [filters.source_provider])
    if filters.origin_workspace is not None:
        where.add(workspace_origin_sql(), (json.dumps((filters.origin_workspace, *filters.linked_origins)),) * 2)


def _retirement(where: _Where, filters: Filters, database: str) -> None:
    if filters.retired_how is not None:
        where.add(f"({retired_how_sql(database=database)}) IN ({','.join('?' for _ in filters.retired_how)})",
                  filters.retired_how)


def _lifecycle(where: _Where, filters: Filters, now_text: str) -> None:
    if filters.lifecycle == vocabulary.INAPPLICABLE:
        where.add(f'NOT ({_LIVE_SQL})')
    elif filters.lifecycle is not None:
        # Attention is derived from the stored deadline. Deadlines are stored
        # times, so they compare through the same fixed-precision key as the
        # read instant.
        dormant_key = padded_time_sql('rec.dormant_at')
        where.add(_LIVE_SQL)
        where.add(f'{dormant_key} > ?' if filters.lifecycle == 'active' else f'{dormant_key} <= ?', [now_text])


def _tier(where: _Where, filters: Filters, now_text: str) -> None:
    if filters.tier == vocabulary.INAPPLICABLE:
        where.add(f'NOT ({_LIVE_SQL})')
    elif filters.tier is not None:
        # Tier is derived the way the lifecycle derivation does: long while
        # an automatic long period is still running at the instant of the
        # read. A stored tier mode this build cannot interpret has no tier.
        where.add(f"{_LIVE_SQL} AND rec.tier_mode = 'auto'")
        long_now = ("(rec.auto_long_until IS NOT NULL AND "
                    f"{padded_time_sql('rec.auto_long_until')} > ?)")
        where.add(long_now if filters.tier == 'long' else 'NOT ' + long_now, [now_text])


def _numbers(where: _Where, filters: Filters) -> None:
    if filters.size is not None:
        # A size that cannot be read stays a candidate, so the reader that confirms the record reports it.
        clause, params = range_sql(memory_size_sql(), filters.size)
        where.add(f'({memory_size_sql()} IS NULL OR {clause})', params)
    if filters.citations is not None:
        from daecore.memory.citation_lookup import assertion_count_sql

        where.add(*range_sql(assertion_count_sql('rec.payload'), filters.citations))


def _authors(where: _Where, filters: Filters, database: str) -> None:
    if filters.created_by is not None:
        inner, params = _attribution_sql(_EVENT_FIELD, filters.created_by)
        where.add(
            f"EXISTS (SELECT 1 FROM {database}.events e WHERE e.record_id = rec.id AND e.event_type = 'created'"
            + ''.join(' AND ' + clause for clause in inner) + ')',
            params,
        )
    if filters.contributed_by is not None:
        where.add(*_contribution_sql(filters, database=database))


def contribution_sql(filters: Filters, source: str, *, database: str = 'main') -> tuple[str, list[Any]] | None:
    """SQL that holds for one contribution ``contributed_by`` asks for, or None when ``source`` holds none.

    ``source`` is ``event``, a retained event ``e``, or ``note``, a current
    note ``n``. The selection and the contributor split both read it, so a
    split counts the contribution its condition matched.
    """
    predicate = filters.contributed_by
    action = predicate.get('action')
    if source == 'event':
        if action == NOTE_ACTION:
            return None
        field = f"json_extract({contribution_metadata_sql(database=database)}, '$.{{key}}')"
        clauses, params = _attribution_sql(field, predicate)
        event_types = EVENT_ACTIONS[action] if action else tuple(EVENT_TYPE_ACTION)
        clauses.append('e.event_type IN (' + ','.join('?' for _ in event_types) + ')')
        params.extend(event_types)
        at = padded_time_sql('e.created_at')
    else:
        if action not in (None, NOTE_ACTION):
            return None
        clauses, params = _attribution_sql(_NOTE_FIELD, predicate)
        at = padded_time_sql(note_field('at'))
    if filters.contributed is not None:
        clause, clause_params = filters.contributed.sql(at)
        clauses.append(clause)
        params.extend(clause_params)
    return ' AND '.join(clauses) or '1', params


def _contribution_sql(filters: Filters, *, database: str) -> tuple[str, list[Any]]:
    """True when ``rec`` has one contribution meeting every ``contributed_by`` field:
    a retained event or, for ``annotated``, a current note."""
    sources: list[str] = []
    params: list[Any] = []
    if (event := contribution_sql(filters, 'event', database=database)) is not None:
        sources.append(f'EXISTS (SELECT 1 FROM {database}.events e WHERE e.record_id = rec.id AND {event[0]})')
        params.extend(event[1])
    if (note := contribution_sql(filters, 'note')) is not None:
        sources.append(f"EXISTS (SELECT 1 FROM {note_rows('rec.payload')} WHERE {note[0]})")
        params.extend(note[1])
    return '(' + ' OR '.join(sources) + ')', params
