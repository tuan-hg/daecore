"""Closed evidence filters shared by exact reads and deliberate memory selection."""
from __future__ import annotations

import string
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import date, timedelta
from types import MappingProxyType
from typing import Any

from daecore import read_vocabulary as vocabulary
from daecore.classifier import agent_contract as classifier
from daecore.classifier.labels import label_expressions, scored_sql, strong_facet_sql
from daecore.link_contract import DEFAULT_LINK_KINDS
from daecore.memory.canonical.correction_reads import RETIREMENT_KINDS, retirement_sql
from daecore.memory.canonical.query_projection import padded_time_sql
from daecore.memory.records.authoring import model_key, model_key_sql
from daecore.storage.index.text_match import CompiledQuery, QueryError, QueryLimits, compile_query
from daecore.time_utils import UTC_CALENDAR, Calendar, DateSelection, civil_date


class FilterError(ValueError):
    """An unsupported filter, with the existing public error code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# Every field a selection can name, the classifier's among them, in one order.
FIELDS = vocabulary.placed(vocabulary.WHERE, classifier.READ_FIELDS, after=classifier.LABEL_FILTERS_FOLLOW)
# The field that only shapes another's condition, by the field it shapes.
_PARTS = {row.part_of: row for row in FIELDS if row.part_of is not None}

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


@dataclass(frozen=True)
class Filters:
    """One compiled, closed filter set. Absent predicates are unrestricted."""

    id_prefix: tuple[str, ...] = vocabulary.RECORDS
    state: str = 'current'
    # How a retired memory ended; any of the named ways.
    retired_how: tuple[str, ...] | None = None
    # Attribution predicates keep only the keys the caller supplied; a
    # supplied null matches unknown attribution explicitly.
    created_by: dict[str, Any] | None = None
    contributed_by: dict[str, Any] | None = None
    source_provider: str | None = None
    recorded_from: str | None = None
    recorded_to: str | None = None
    # The date selections that decide membership. Their outer bounds, which
    # the browse cursor binds, are recorded_from/recorded_to above and
    # contributed_by's from/to.
    recorded: DateSelection | None = None
    contributed: DateSelection | None = None
    # Whether the record has a date of its own; memory always has one.
    dated: bool | None = None
    # A rolling span of days ending today. It names no dates until a read
    # knows its instant, so :func:`at_read_day` turns it into ``recorded``.
    recorded_within: str | None = None
    label: str | None = None
    # The cut a label filter selects with: the pinned classifier's contract
    # thresholds over each record's stored posteriors (strict), or the
    # stored recall-leaning labels every record carries (loose).
    strict: bool = True
    # Whether the classifier this installation currently runs scored the
    # record: it stamped the row with both artifact identities and every
    # facet posterior, the precondition of the strict cut. Absent is
    # unrestricted; false lists what ``fetch_stats`` counts as unscored.
    scored: bool | None = None
    lifecycle: str | None = None
    tier: str | None = None
    origin_workspace: str | None = None
    query: CompiledQuery | None = None
    # The compiled link conditions (see compile_links), each of which a
    # record's citations, written links or corrections must meet.
    links: tuple[Mapping[str, Any], ...] | None = None
    named_file: str | None = None
    named_file_match: str | None = None
    # Numbers, each as the inclusive range asked for; an open end is None.
    size: tuple[int | None, int | None] | None = None
    lineage_members: tuple[int | None, int | None] | None = None
    citations: tuple[int | None, int | None] | None = None
    passages: tuple[int | None, int | None] | None = None
    # The file a passage or a whole document comes from, by its exact path.
    source_path: str | None = None
    # How a whole document was read, and the exact title of a heading it holds.
    format: tuple[str, ...] | None = None
    heading: str | None = None
    public: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for name in ('created_by', 'contributed_by', 'links', 'public'):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _freeze(value))

    @property
    def wants_memory(self) -> bool:
        return any(prefix in self.lanes for prefix in vocabulary.MEMORY)

    @property
    def wants_corpus(self) -> bool:
        return 'corp_' in self.lanes

    @property
    def wants_documents(self) -> bool:
        return vocabulary.DOCUMENT in self.lanes

    @property
    def wants_sources(self) -> bool:
        """Whether the selection reads the source index: its passages, its whole documents or both."""
        return self.wants_corpus or self.wants_documents

    @property
    def needs_confirmation(self) -> bool:
        """Whether SQL selects candidates that a reader must still confirm.

        Words, links and named files are confirmed in the record. So are two
        numbers no stored column holds: a memory's lineage, and the size of
        a whole document, which is the length of its text.
        """
        return (self.query is not None or self.links is not None or self.named_file is not None
                or self.lineage_members is not None or (self.size is not None and self.wants_documents))

    @property
    def lanes(self) -> tuple[str, ...]:
        """The id prefixes this population selects.

        A condition no record of a kind could meet leaves that kind out of
        the question entirely, so naming it would claim those records were
        considered. A lane that was asked for but could not be opened stays
        named here and is explained by its own notice instead.
        """
        return tuple(prefix for prefix in self.id_prefix if self.excluded_by(prefix) is None)

    def excluded_by(self, kind: str) -> str | None:
        """The first supplied condition no record of ``kind`` could meet.

        A passage or a document is always current, so a retired selection
        leaves both out. Any kind is left out by a condition on a field it
        does not carry, unless the condition asks for exactly the records
        that cannot carry it.
        """
        if kind in vocabulary.SOURCES and self.state == 'retired':
            return 'state: retired'
        return next((row.name for row in FIELDS if kind not in row.carried_by
                     and (value := getattr(self, row.name)) not in (None, _UNSET.get(row.name))
                     and not _asks_inapplicable(row, value)), None)


# What each field holds when the request left it out; such a field selects nothing.
_UNSET = {item.name: item.default for item in fields(Filters)}


def _asks_inapplicable(row: vocabulary.Field, value: Any) -> bool:
    """Whether a condition's value, or one of its values, selects the records that cannot carry its field."""
    return (vocabulary.INAPPLICABLE in row.values
            and vocabulary.INAPPLICABLE in (value if isinstance(value, tuple) else (value,)))


def recorded_windows(today: date) -> dict[str, tuple[date, date]]:
    """The first and last day of each rolling window, both included, for a read made on ``today``."""
    first = {'past_week': today - timedelta(days=6), 'past_month': today - timedelta(days=29),
             'past_year': today - timedelta(days=364), 'year_to_date': date(today.year, 1, 1)}
    return {name: (first[name], today) for name in vocabulary.RECORDED_WINDOWS}


def at_read_day(filters: Filters, today: date, calendar: Calendar) -> Filters:
    """``filters`` with its rolling window resolved to the dates it means on ``today``.

    A window and a named range must both hold, so the dates selected are the
    ones they share; when they share none, nothing is selected.
    """
    if filters.recorded_within is None:
        return filters
    first, last = recorded_windows(today)[filters.recorded_within]
    named_first, named_last = filters.recorded.days if filters.recorded is not None else (None, None)
    if named_first is not None:
        first = max(first, named_first)
    if named_last is not None:
        last = min(last, named_last)
    return replace(filters, recorded=calendar.select(first, last))


def _text(value: Any, name: str, *, limit: int = 200) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise FilterError('invalid_filter', f'{name} must be non-empty text of at most {limit} characters')
    return value.strip()


def _days(raw: Mapping, keys: tuple[str, str], label) -> dict[str, date]:
    """The civil dates ``raw`` names under ``keys``, the first no later than the second."""
    days = {}
    for key in keys:
        if key in raw:
            try:
                day = civil_date(raw[key])
            except ValueError as exc:
                raise FilterError('invalid_filter', f'{label(key)}: {exc}') from exc
            if day is None:
                raise FilterError('invalid_filter', f'{label(key)} must be a date')
            days[key] = day
    first, last = keys
    if first in days and last in days and days[first] > days[last]:
        raise FilterError('invalid_filter', f'{label(first)} must not be after {label(last)}')
    return days


def _attribution(raw: Any, name: str, rows: tuple[vocabulary.Field, ...],
                 calendar: Calendar) -> tuple[dict[str, Any], DateSelection | None]:
    """One author or contribution condition, checked by the rows of its parts; its days bound one span."""
    if not isinstance(raw, dict) or not raw:
        raise FilterError('invalid_filter', f'{name} must be an object with at least one predicate field')
    unknown = set(raw) - {row.name for row in rows}
    if unknown:
        raise FilterError('invalid_filter', f'{name} carries unknown field(s): ' + ', '.join(sorted(map(str, unknown))))
    out: dict[str, Any] = {}
    for row in rows:
        if row.name not in raw or row.shape == 'day':
            continue
        if row.requires is not None and row.requires not in raw:
            raise FilterError('invalid_filter', f'{name}.{row.name} needs {name}.{row.requires}')
        value = raw[row.name]
        if row.shape == 'name':
            # A null name selects unknown attribution.
            out[row.name] = None if value is None else _text(value, f'{name}.{row.name}')
        elif row.shape == 'flag':
            if not isinstance(value, bool):
                raise FilterError('invalid_filter', f'{name}.{row.name} must be true or false')
            out[row.name] = value
        else:
            if not isinstance(value, str) or value not in row.values:
                raise FilterError('invalid_filter', f'{name}.{row.name} must be one of ' + ', '.join(row.values))
            out[row.name] = value
    bounds = tuple(row.name for row in rows if row.shape == 'day')
    days = _days(raw, bounds, lambda key: f'{name}.{key}') if bounds else {}
    selection = calendar.select(*(days.get(bound) for bound in bounds)) if days else None
    hull = (selection and selection.hull) or (None, None)
    out.update({key: bound for key, bound in zip(bounds, hull, strict=False) if key in days})
    return out, selection


def _number(row: vocabulary.Field, value: Any) -> tuple[int | None, int | None]:
    """The inclusive range a number condition names: one of the field's buckets, or min, max or both."""
    if isinstance(value, str) and value in row.values:
        first, end = vocabulary.BUCKETS[row.name][value]
        return first, None if end is None else end - 1
    bounds = {key: bound for key, bound in value.items() if bound is not None} if isinstance(value, dict) else None
    if (not bounds or set(bounds) - {'min', 'max'}
            or any(type(bound) is not int or bound < 0 for bound in bounds.values())):
        raise FilterError('invalid_filter', f'{row.name} must be '
                          + ('one of ' + ', '.join(row.values) + ', or ' if row.values else '')
                          + 'an object with min, max or both, each a whole number of 0 or more')
    low, high = bounds.get('min'), bounds.get('max')
    if low is not None and high is not None and low > high:
        raise FilterError('invalid_filter', f'{row.name}.min must not be above {row.name}.max')
    return low, high


def within(value: int, bounds: tuple[int | None, int | None]) -> bool:
    """Whether ``value`` falls in an inclusive range, either end of which may be open."""
    low, high = bounds
    return (low is None or value >= low) and (high is None or value <= high)


def range_sql(expression: str, bounds: tuple[int | None, int | None]) -> tuple[str, list[int]]:
    """SQL testing that ``expression`` falls in an inclusive range, with its parameters."""
    clauses, params = [], []
    for operator, bound in (('>=', bounds[0]), ('<=', bounds[1])):
        if bound is not None:
            clauses.append(f'{expression} {operator} ?')
            params.append(bound)
    return ' AND '.join(clauses), params


def _choice(row: vocabulary.Field, value: Any) -> str:
    if not isinstance(value, str) or value not in row.values:
        raise FilterError('invalid_filter', f'{row.name} must be one of ' + ', '.join(row.values))
    return value


# The shapes whose value is checked on its own, wherever the field stands.
_PLAIN = frozenset({'choice', 'choices', 'flag', 'number', 'text', 'exact'})


def _plain(row: vocabulary.Field, value: Any) -> tuple[Any, Any]:
    """A value of a plain shape, compiled, and as the request is echoed with it."""
    if row.shape == 'choice':
        chosen = _choice(row, value)
        return chosen, chosen
    if row.shape == 'choices':
        if (not isinstance(value, list) or not value or any(item not in row.values for item in value)
                or len(set(value)) != len(value)):
            raise FilterError('invalid_filter', f'{row.name} must be a nonempty subset of ' + ', '.join(row.values))
        chosen = tuple(item for item in row.values if item in value)
        return chosen, list(chosen)
    if row.shape == 'flag':
        if not isinstance(value, bool):
            raise FilterError('invalid_filter', f'{row.name} must be true or false')
        return value, value
    if row.shape == 'number':
        bounds = _number(row, value)
        return bounds, value if isinstance(value, str) else {
            key: bound for key, bound in zip(('min', 'max'), bounds, strict=True) if bound is not None}
    if row.shape == 'text':
        text = _text(value, row.name, limit=row.limit)
        return text, text
    if not isinstance(value, str) or not value or len(value) > row.limit:
        raise FilterError('invalid_filter', f'{row.name} must be non-empty text of at most {row.limit} characters')
    return value, value


def compile_filters(raw: Any, *, resolve_workspace, calendar: Calendar | None = None) -> Filters:
    """Validate the closed public filter shape; ``resolve_workspace`` maps a public name.

    Each supplied field is checked by its row's shape, in the vocabulary's
    order, and then the rules that span fields. ``calendar`` resolves date
    filters: an agent's request passes the one it captured, and other callers
    select UTC days.
    """
    if calendar is None:
        calendar = UTC_CALENDAR
    if raw is None:
        return Filters()
    if not isinstance(raw, dict):
        raise FilterError('invalid_filter', 'the selection must be an object')
    unknown = set(raw) - {row.name for row in FIELDS}
    if unknown:
        raise FilterError('invalid_filter', 'unknown field(s): ' + ', '.join(sorted(map(str, unknown))))
    values: dict[str, Any] = {}
    public: dict[str, Any] = {}
    # The two day fields bound one span, first day then last; both are read where the first stands.
    first, last = (row.name for row in FIELDS if row.shape == 'day')
    for row in FIELDS:
        if row.part_of is not None:
            continue
        # A part shapes its owner's condition and selects nothing alone; it is checked where its
        # owner stands, before the owner reads it.
        part = _PARTS.get(row.name)
        shaped = _choice(part, raw[part.name]) if part is not None and raw.get(part.name) is not None else None
        if row.name == first:
            days = _days(raw, (first, last), str)
            if days:
                values['recorded'] = calendar.select(days.get(first), days.get(last))
                for key, bound in zip((first, last), values['recorded'].hull or (None, None), strict=True):
                    if key in days:
                        values[key] = bound
                        public[key] = raw[key]
        if row.name not in raw or row.shape == 'day':
            continue
        if row.requires is not None and row.requires not in raw:
            raise FilterError('invalid_filter', f'{row.name} requires {row.requires}')
        value = raw[row.name]
        if row.shape in _PLAIN:
            values[row.name], public[row.name] = _plain(row, value)
        elif row.shape == 'workspace':
            public[row.name] = _text(value, row.name, limit=row.limit)
            values[row.name] = resolve_workspace(public[row.name])
        elif row.shape == 'author':
            values[row.name], _ = _attribution(value, row.name, vocabulary.AUTHOR, calendar)
            public[row.name] = dict(values[row.name])
        elif row.shape == 'contribution':
            values[row.name], values['contributed'] = _attribution(value, row.name, vocabulary.CONTRIBUTION, calendar)
            public[row.name] = dict(values[row.name])
        elif row.shape == 'words':
            # Omitted, null or blank words filter nothing, and their mode then has none to shape.
            if value is not None and not (isinstance(value, str) and not value.strip()):
                words = _text(value, row.name, limit=row.limit)
                try:
                    values['query'] = compile_query(words, mode=shaped or 'all', limits=QueryLimits(row.limit))
                except QueryError as exc:
                    raise FilterError('invalid_filter', str(exc)) from exc
                public.update({row.name: words, 'match': values['query'].mode})
        elif row.shape == 'links':
            try:
                values[row.name], public[row.name] = compile_links(value)
            except ValueError as exc:
                raise FilterError('invalid_filter', f'{row.name}: {exc}') from exc
        else:
            raise RuntimeError(f'the read vocabulary names a shape no compiler handles: {row.shape}')
    if values.get('scored') is False and 'label' in values and values.get('strict', True):
        raise FilterError(
            'invalid_filter',
            'scored: false cannot combine with a label under the strict cut, which only scored records '
            'can match; use strict: false to match unscored records by their stored labels',
        )
    compiled = Filters(public=public, **values)
    if not compiled.lanes:
        # A condition leaves out every kind the request reads; name it and the kinds that could meet it.
        name = compiled.excluded_by(compiled.id_prefix[0])
        carriers = next((row.carried_by for row in FIELDS if row.name == name), ('mem_',))
        raise FilterError(
            'invalid_filter',
            f'{name} can hold only for {" and ".join(carriers)} records, and id_prefix '
            f'{"names" if "id_prefix" in raw else "reads"} {" and ".join(compiled.id_prefix)}'
            f'{"" if "id_prefix" in raw else " unless given"}; drop that condition or name '
            f'{" or ".join(carriers)} in id_prefix',
        )
    if compiled.state == 'current' and compiled.retired_how and vocabulary.INAPPLICABLE not in compiled.retired_how:
        raise FilterError(
            'invalid_filter',
            'retired_how names how retired memory ended, and state is current unless given; '
            'set state to retired or all',
        )
    return compiled


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze(item) for item in value)
    return value


def plain_filter(value):
    if isinstance(value, Mapping):
        return {key: plain_filter(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [plain_filter(item) for item in value]
    return value


# The keys that describe links a record itself writes, and the kinds a written link has.
_WRITES = ('status', 'resolution', 'target', 'target_in')
WRITTEN_KINDS = ('points_to', 'mentions')


def compile_links(raw: Any) -> tuple[tuple[Mapping[str, Any], ...], list[dict[str, Any]]]:
    """The independent link conditions of a selection, compiled, and as the request is echoed with them.

    A compiled condition names the ``kinds`` it reads and its ``direction``,
    with any of status, resolution, target, target_in, items, occurrences and
    absent that it asks for. No legacy spelling is accepted.
    """
    if not isinstance(raw, list) or not raw:
        raise ValueError('links must be a nonempty list of conditions')
    compiled, public = [], []
    for position, condition in enumerate(raw, 1):
        try:
            one, echoed = _link_condition(condition)
        except ValueError as exc:
            raise ValueError(f'condition {position}: {exc}' if len(raw) > 1 else str(exc)) from exc
        compiled.append(one)
        public.append(echoed)
    return tuple(compiled), public


def _link_condition(raw: Any) -> tuple[Mapping[str, Any], dict[str, Any]]:
    if not isinstance(raw, dict):
        raise ValueError('each condition must be an object')
    unknown = set(raw) - {row.name for row in vocabulary.LINK}
    if unknown:
        raise ValueError('unknown field(s): ' + ', '.join(sorted(map(str, unknown))))
    given, public = {}, {}
    # A null key is one left unsaid.
    for row in vocabulary.LINK:
        if raw.get(row.name) is not None:
            given[row.name], public[row.name] = _plain(row, raw[row.name])
    kind = given.get('kind', 'any')
    status, resolution = given.get('status'), given.get('resolution')
    if status is not None and resolution is not None:
        raise ValueError('a citation has a status and a written link a resolution; name one of them')
    if 'owner' in given and kind == 'replaces':
        raise ValueError('a replaces link is written nowhere, so it has no owner; owner describes cites, '
                         'points_to and mentions')
    if status is not None and kind not in ('cites', 'any'):
        raise ValueError('status describes a citation: use kind cites')
    if resolution is not None and kind not in (*WRITTEN_KINDS, 'any'):
        raise ValueError('resolution describes a written link: use kind points_to or mentions')
    if 'target_in' in given and not given['target_in'].startswith(vocabulary.DOCUMENT):
        raise ValueError('target_in names a document by its doc_ id')
    writes = [name for name in _WRITES if name in given]
    if writes and given.get('direction', 'out') != 'out':
        raise ValueError(f'{writes[0]} describes links the record itself writes: use direction out or leave it out')
    if given.get('absent') and set(given) - {'kind', 'direction', 'absent'}:
        raise ValueError('absent takes only kind and direction')
    if kind != 'any':
        kinds = (kind,)
    elif status is not None:
        kinds = ('cites',)
    elif resolution is not None:
        kinds = WRITTEN_KINDS
    else:
        # Every kind but replaces is written in some text.
        kinds = tuple(name for name in DEFAULT_LINK_KINDS if name != 'replaces') if 'owner' in given else DEFAULT_LINK_KINDS
    compiled: dict[str, Any] = {'kinds': kinds, 'direction': 'out' if writes else given.get('direction', 'both')}
    compiled.update({name: given[name] for name in (*_WRITES, 'owner', 'items', 'occurrences') if name in given})
    if given.get('absent'):
        compiled['absent'] = True
    return MappingProxyType(compiled), public


def requires_a_link(condition: Mapping[str, Any]) -> bool:
    """Whether only a record with a link of the compiled condition's kind and direction can meet it:
    absence, and a range that zero meets, select records without one."""
    if condition.get('absent'):
        return False
    ranges = [condition[name] for name in ('items', 'occurrences') if name in condition]
    return not ranges or any((low or 0) >= 1 for low, _high in ranges)


def compile_link_split(dimensions: Collection[str]) -> Mapping[str, Any]:
    """The links a count's link splits read, compiled as the condition that holds every value of their keys.

    A bucket then lists back by that condition with its own values. A split
    by status, resolution or target describes the links a record writes, as
    those keys do on a condition; kind, owner and items read both directions
    otherwise.
    """
    given: dict[str, Any] = {}
    for dimension, key in (('link_status', 'status'), ('link_resolution', 'resolution'), ('link_owner', 'owner')):
        if dimension in dimensions:
            given[key] = list(vocabulary.field(vocabulary.LINK, key).values)
    if 'link_target' in dimensions:
        given['direction'] = 'out'
    if 'status' in given and 'resolution' in given:
        raise ValueError('link_status splits citations and link_resolution written links; group by one of them')
    return _link_condition(given)[0]


def workspace_origin_sql() -> str:
    """Attribution over a canonical payload named rec, with two bound origin IDs."""
    return ("(json_extract(rec.payload, '$.workspace_id') = ? OR EXISTS ("
            "SELECT 1 FROM json_each(rec.payload, '$.metadata.corroboration_origins') o "
            "WHERE o.type = 'text' AND o.value = ?))")


def retained_origin_exists(connection, workspace_id: str) -> bool:
    return connection.execute(
        "WITH origins AS (SELECT CASE WHEN json_valid(payload) THEN payload ELSE '{}' END AS payload "
        "FROM records) SELECT 1 FROM origins rec WHERE " + workspace_origin_sql() + ' LIMIT 1',
        (workspace_id, workspace_id),
    ).fetchone() is not None


def resolve_origin_workspace(registry, token: str, *, retained_origin) -> tuple[str, str]:
    """Resolve registration names or a full historical ID proved by retained memory."""
    from daecore.workspace.identity import is_workspace_id
    from daecore.workspace.scope import display_label, resolve_selector

    text = token.strip()
    if is_workspace_id(text) and registry.get(text) is None and retained_origin(text):
        return text, text
    entry = resolve_selector(registry, text)
    return entry.workspace_id, display_label(entry, registry)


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


def requires_labels(filters: Filters) -> bool:
    """Whether answering this explicit filter requires readable classifier labels."""
    return filters.label is not None or filters.scored is not None or 'strict' in filters.public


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
    clauses: list[str] = []
    params: list[Any] = []
    # The compact query projection mirrors origin and retirement, so these
    # filters read no record rows; only the page's records are read whole.
    prefixes = [prefix for prefix in filters.lanes if prefix in vocabulary.MEMORY]
    origins = {'mem_': 'authored', 'imp_': 'imported'}
    clauses.append('r.origin IN (' + ','.join('?' for _ in prefixes) + ')')
    params.extend(origins[prefix] for prefix in prefixes)
    if filters.state == 'current':
        clauses.append(_CURRENT_SQL)
    elif filters.state == 'retired':
        clauses.append(f'NOT ({_CURRENT_SQL})')
    if filters.dated is False:
        # Every memory is dated by when it was saved or written.
        clauses.append('0')
    if filters.recorded is not None:
        # A memory's timeline is always an instant, so its spans alone decide.
        clause, clause_params = filters.recorded.sql('r.timeline_at')
        clauses.append(clause)
        params.extend(clause_params)
    label_clauses, label_params = label_filter_sql(
        filters, input_expr='rec.classifier_input_digest', contract=contract, database=database,
    )
    clauses.extend(label_clauses)
    params.extend(label_params)
    if filters.source_provider is not None:
        # Only an import names the tool it came from; the read holds no other kind.
        clauses.append("json_extract(rec.payload, '$.metadata._daecore_source_kind') = ?")
        params.append(filters.source_provider)
    if filters.origin_workspace is not None:
        clauses.append(workspace_origin_sql())
        params.extend((filters.origin_workspace, filters.origin_workspace))
    if filters.retired_how is not None:
        clauses.append(f"({retired_how_sql(database=database)}) IN ({','.join('?' for _ in filters.retired_how)})")
        params.extend(filters.retired_how)
    if filters.lifecycle == vocabulary.INAPPLICABLE:
        clauses.append(f'NOT ({_LIVE_SQL})')
    elif filters.lifecycle is not None:
        # Attention is derived from the stored deadline. Deadlines are stored
        # times, so they compare through the same fixed-precision key as the
        # read instant.
        dormant_key = padded_time_sql('rec.dormant_at')
        clauses.append(_LIVE_SQL)
        clauses.append(f'{dormant_key} > ?' if filters.lifecycle == 'active' else f'{dormant_key} <= ?')
        params.append(now_text)
    if filters.tier == vocabulary.INAPPLICABLE:
        clauses.append(f'NOT ({_LIVE_SQL})')
    elif filters.tier is not None:
        # Tier is derived the way the lifecycle derivation does: long while
        # an automatic long period is still running at the instant of the
        # read. A stored tier mode this build cannot interpret has no tier.
        clauses.append(f"{_LIVE_SQL} AND rec.tier_mode = 'auto'")
        long_now = ("(rec.auto_long_until IS NOT NULL AND "
                    f"{padded_time_sql('rec.auto_long_until')} > ?)")
        clauses.append(long_now if filters.tier == 'long' else 'NOT ' + long_now)
        params.append(now_text)
    if filters.size is not None:
        # A size that cannot be read stays a candidate, so the reader that confirms the record reports it.
        clause, clause_params = range_sql(memory_size_sql(), filters.size)
        clauses.append(f'({memory_size_sql()} IS NULL OR {clause})')
        params.extend(clause_params)
    if filters.citations is not None:
        from daecore.memory.citation_lookup import assertion_count_sql

        clause, clause_params = range_sql(
            assertion_count_sql('rec.payload'), filters.citations)
        clauses.append(clause)
        params.extend(clause_params)
    if filters.created_by is not None:
        inner, inner_params = _attribution_sql(_EVENT_FIELD, filters.created_by)
        clauses.append(
            f"EXISTS (SELECT 1 FROM {database}.events e WHERE e.record_id = rec.id AND e.event_type = 'created'"
            + ''.join(' AND ' + clause for clause in inner) + ')'
        )
        params.extend(inner_params)
    if filters.contributed_by is not None:
        clause, clause_params = _contribution_sql(filters, database=database)
        clauses.append(clause)
        params.extend(clause_params)
    return ' AND '.join(clauses), params


def contribution_sql(filters: Filters, source: str) -> tuple[str, list[Any]] | None:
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
        clauses, params = _attribution_sql(_EVENT_FIELD, predicate)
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
    if (event := contribution_sql(filters, 'event')) is not None:
        sources.append(f'EXISTS (SELECT 1 FROM {database}.events e WHERE e.record_id = rec.id AND {event[0]})')
        params.extend(event[1])
    if (note := contribution_sql(filters, 'note')) is not None:
        sources.append(f"EXISTS (SELECT 1 FROM {note_rows('rec.payload')} WHERE {note[0]})")
        params.extend(note[1])
    return '(' + ' OR '.join(sources) + ')', params
