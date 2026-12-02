"""Compile a written selection into `Filters`: each field checked by its shape in the read vocabulary,
then the rules that span fields."""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import Any

from daecore import read_vocabulary as vocabulary
from daecore.link_contract import DEFAULT_LINK_KINDS, WRITTEN_KINDS
from daecore.memory.filtering import FIELDS, FilterError, Filters
from daecore.storage.index.text_match import QueryError, QueryLimits, compile_query
from daecore.time_utils import UTC_CALENDAR, Calendar, DateSelection, civil_date

# The field that only shapes another's condition, by the field it shapes.
_PARTS = {row.part_of: row for row in FIELDS if row.part_of is not None}
# The two day fields bound one span, first day then last; both are read where the first stands.
_FIRST_DAY, _LAST_DAY = (row.name for row in FIELDS if row.shape == 'day')


def _text(value: Any, name: str, *, limit: int = 200) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise FilterError('invalid_filter', f'{name} must be non-empty text of at most {limit} characters')
    return value.strip()


def _days(raw: Mapping, keys: tuple[str, str], label) -> dict[str, date]:
    """The civil dates ``raw`` names under ``keys``, the first no later than the second."""
    days = {}
    for key in keys:
        if key in raw:
            days[key] = _day(raw[key], label(key))
    first, last = keys
    if first in days and last in days and days[first] > days[last]:
        raise FilterError('invalid_filter', f'{label(first)} must not be after {label(last)}')
    return days


def _day(value: Any, label: str) -> date:
    try:
        day = civil_date(value)
    except ValueError as exc:
        raise FilterError('invalid_filter', f'{label}: {exc}') from exc
    if day is None:
        raise FilterError('invalid_filter', f'{label} must be a date')
    return day


def _condition_parts(raw: Any, name: str, rows: tuple[vocabulary.Field, ...],
                 calendar: Calendar) -> tuple[dict[str, Any], DateSelection | None]:
    """Check a compound predicate against its declared parts and resolve its local dates together."""
    if not isinstance(raw, dict) or not raw:
        raise FilterError('invalid_filter', f'{name} must be an object with at least one predicate field')
    unknown = set(raw) - {row.name for row in rows}
    if unknown:
        raise FilterError('invalid_filter', f'{name} carries unknown field(s): ' + ', '.join(sorted(map(str, unknown))))
    out = {row.name: _condition_part(row, raw, name) for row in rows if row.name in raw and row.shape != 'day'}
    bounds = tuple(row.name for row in rows if row.shape == 'day')
    days = _days(raw, bounds, lambda key: f'{name}.{key}') if bounds else {}
    selection = calendar.select(*(days.get(bound) for bound in bounds)) if days else None
    hull = (selection and selection.hull) or (None, None)
    out.update({key: bound for key, bound in zip(bounds, hull, strict=False) if key in days})
    return out, selection


def _condition_part(row: vocabulary.Field, raw: Mapping[str, Any], name: str) -> Any:
    """One non-date part of a compound predicate."""
    label, value = f'{name}.{row.name}', raw[row.name]
    if row.requires is not None and row.requires not in raw:
        raise FilterError('invalid_filter', f'{label} needs {name}.{row.requires}')
    if row.shape == 'name':
        # A null name selects unknown attribution.
        return None if value is None else _text(value, label)
    if row.shape == 'flag':
        return _flag(row, value, label)[0]
    return _choice(row, value, label)


def _number(row: vocabulary.Field, value: Any) -> tuple[int | None, int | None]:
    """The inclusive range a number condition names: one of the field's buckets, or min, max or both."""
    if isinstance(value, str) and value in row.values:
        first, end = vocabulary.BUCKETS[row.name][value]
        return first, None if end is None else end - 1
    bounds = _range_bounds(value)
    if bounds is None:
        raise FilterError('invalid_filter', f'{row.name} must be '
                          + ('one of ' + ', '.join(row.values) + ', or ' if row.values else '')
                          + 'an object with min, max or both, each a whole number of 0 or more')
    low, high = bounds.get('min'), bounds.get('max')
    if low is not None and high is not None and low > high:
        raise FilterError('invalid_filter', f'{row.name}.min must not be above {row.name}.max')
    return low, high


def _range_bounds(value: Any) -> dict[str, int] | None:
    """The min and max a range gives, a null bound left out; None when it is no range of whole numbers of 0 or more."""
    if not isinstance(value, dict):
        return None
    bounds = {key: bound for key, bound in value.items() if bound is not None}
    if not bounds or set(bounds) - {'min', 'max'}:
        return None
    if any(type(bound) is not int or bound < 0 for bound in bounds.values()):
        return None
    return bounds


def _choice(row: vocabulary.Field, value: Any, label: str | None = None) -> str:
    if not isinstance(value, str) or value not in row.values:
        raise FilterError('invalid_filter', f'{label or row.name} must be one of ' + ', '.join(row.values))
    return value


# A value of each plain shape, compiled, and as the request is echoed with it.

def _one_choice(row: vocabulary.Field, value: Any) -> tuple[Any, Any]:
    chosen = _choice(row, value)
    return chosen, chosen


def _several_choices(row: vocabulary.Field, value: Any) -> tuple[Any, Any]:
    if (not isinstance(value, list) or not value or any(item not in row.values for item in value)
            or len(set(value)) != len(value)):
        raise FilterError('invalid_filter', f'{row.name} must be a nonempty subset of ' + ', '.join(row.values))
    chosen = tuple(item for item in row.values if item in value)
    return chosen, list(chosen)


def _flag(row: vocabulary.Field, value: Any, label: str | None = None) -> tuple[Any, Any]:
    if not isinstance(value, bool):
        raise FilterError('invalid_filter', f'{label or row.name} must be true or false')
    return value, value


def _range(row: vocabulary.Field, value: Any) -> tuple[Any, Any]:
    bounds = _number(row, value)
    return bounds, value if isinstance(value, str) else {
        key: bound for key, bound in zip(('min', 'max'), bounds, strict=True) if bound is not None}


def _trimmed_text(row: vocabulary.Field, value: Any) -> tuple[Any, Any]:
    text = _text(value, row.name, limit=row.limit)
    return text, text


def _exact_text(row: vocabulary.Field, value: Any) -> tuple[Any, Any]:
    if not isinstance(value, str) or not value or len(value) > row.limit:
        raise FilterError('invalid_filter', f'{row.name} must be non-empty text of at most {row.limit} characters')
    return value, value


# The shapes whose value is checked on its own, wherever the field stands.
_PLAIN: dict[str, Callable[[vocabulary.Field, Any], tuple[Any, Any]]] = {
    'choice': _one_choice, 'choices': _several_choices, 'flag': _flag, 'number': _range, 'text': _trimmed_text,
    'exact': _exact_text,
}


def _plain(row: vocabulary.Field, value: Any) -> tuple[Any, Any]:
    """A value of a plain shape, compiled, and as the request is echoed with it."""
    return _PLAIN[row.shape](row, value)


@dataclass
class _Written:
    """A written selection while it is compiled: what each field compiled to, and how the request is echoed."""

    raw: Mapping[str, Any]
    resolve_workspace: Callable[[str], str | tuple[str, ...]]
    calendar: Calendar
    values: dict[str, Any] = field(default_factory=dict)
    public: dict[str, Any] = field(default_factory=dict)
    # What the field that shapes another's condition chose, by the field it shapes.
    parts: dict[str, str] = field(default_factory=dict)

    def read(self, row: vocabulary.Field) -> None:
        """Check and compile the field ``row``, where it stands in the vocabulary's order."""
        # A part shapes its owner's condition and selects nothing alone; it is checked where its
        # owner stands, before the owner reads it.
        part = _PARTS.get(row.name)
        if part is not None and self.raw.get(part.name) is not None:
            self.parts[row.name] = _choice(part, self.raw[part.name])
        if row.name == _FIRST_DAY:
            self._read_days()
        if row.name not in self.raw or row.shape == 'day':
            return
        if row.requires is not None and row.requires not in self.raw:
            raise FilterError('invalid_filter', f'{row.name} requires {row.requires}')
        reader = _READERS.get(row.shape)
        if reader is None:
            raise RuntimeError(f'the read vocabulary names a shape no compiler handles: {row.shape}')
        reader(self, row, self.raw[row.name])

    def _read_days(self) -> None:
        days = _days(self.raw, (_FIRST_DAY, _LAST_DAY), str)
        if not days:
            return
        self.values['recorded'] = self.calendar.select(days.get(_FIRST_DAY), days.get(_LAST_DAY))
        for key, bound in zip((_FIRST_DAY, _LAST_DAY), self.values['recorded'].hull or (None, None), strict=True):
            if key in days:
                self.values[key] = bound
                self.public[key] = self.raw[key]

    def plain(self, row: vocabulary.Field, value: Any) -> None:
        self.values[row.name], self.public[row.name] = _plain(row, value)

    def workspace(self, row: vocabulary.Field, value: Any) -> None:
        self.public[row.name] = _text(value, row.name, limit=row.limit)
        selected = self.resolve_workspace(self.public[row.name])
        if isinstance(selected, tuple):
            self.values[row.name], *others = selected
            self.values['linked_origins'] = tuple(others)
        else:
            self.values[row.name] = selected

    def author(self, row: vocabulary.Field, value: Any) -> None:
        self.values[row.name], _ = _condition_parts(value, row.name, vocabulary.AUTHOR, self.calendar)
        self.public[row.name] = dict(self.values[row.name])

    def contribution(self, row: vocabulary.Field, value: Any) -> None:
        self.values[row.name], self.values['contributed'] = _condition_parts(
            value, row.name, vocabulary.CONTRIBUTION, self.calendar)
        self.public[row.name] = dict(self.values[row.name])

    def words(self, row: vocabulary.Field, value: Any) -> None:
        # Omitted, null or blank words filter nothing, and their mode then has none to shape.
        if value is None or (isinstance(value, str) and not value.strip()):
            return
        words = _text(value, row.name, limit=row.limit)
        try:
            self.values['query'] = compile_query(words, mode=self.parts.get(row.name) or 'all', limits=QueryLimits(row.limit))
        except QueryError as exc:
            raise FilterError('invalid_filter', str(exc)) from exc
        self.public.update({row.name: words, 'match': self.values['query'].mode})

    def return_window(self, row: vocabulary.Field, value: Any) -> None:
        parts, dates = _condition_parts(value, row.name, vocabulary.RETURN_WINDOWS[row.name], self.calendar)
        self.public[row.name] = {key: parts[key] if key == 'client' else value[key] for key in parts}
        if row.name == 'returned_by_recall':
            self.values[row.name] = self.public[row.name]
            self.values['return_days'] = dates
        else:
            self.values[row.name] = dates

    def links(self, row: vocabulary.Field, value: Any) -> None:
        try:
            self.values[row.name], self.public[row.name] = compile_links(value)
        except ValueError as exc:
            raise FilterError('invalid_filter', f'{row.name}: {exc}') from exc


# How a field of each shape is read; the day fields are read together where the first stands.
_READERS: dict[str, Callable[[_Written, vocabulary.Field, Any], None]] = {
    **dict.fromkeys(_PLAIN, _Written.plain), 'workspace': _Written.workspace, 'author': _Written.author,
    'contribution': _Written.contribution, 'words': _Written.words, 'links': _Written.links,
    'return_window': _Written.return_window,
}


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
    written = _Written(raw, resolve_workspace, calendar)
    for row in FIELDS:
        if row.part_of is None:
            written.read(row)
    _refuse_a_strict_label_of_unscored_records(written.values)
    compiled = Filters(public=written.public, **written.values)
    _refuse_a_selection_no_kind_can_meet(compiled, raw)
    _refuse_a_retirement_of_current_memory(compiled)
    return compiled


def _refuse_a_strict_label_of_unscored_records(values: Mapping[str, Any]) -> None:
    if values.get('scored') is False and 'label' in values and values.get('strict', True):
        raise FilterError(
            'invalid_filter',
            'scored: false cannot combine with a label under the strict cut, which only scored records '
            'can match; use strict: false to match unscored records by their stored labels',
        )


def _refuse_a_selection_no_kind_can_meet(compiled: Filters, raw: Mapping[str, Any]) -> None:
    if compiled.lanes:
        return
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


def _refuse_a_retirement_of_current_memory(compiled: Filters) -> None:
    if compiled.state == 'current' and compiled.retired_how and vocabulary.INAPPLICABLE not in compiled.retired_how:
        raise FilterError(
            'invalid_filter',
            'retired_how names how retired memory ended, and state is current unless given; '
            'set state to retired or all',
        )


# The keys that describe links a record itself writes.
_WRITES = ('status', 'resolution', 'target', 'target_in')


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
    writes = [name for name in _WRITES if name in given]
    for broken, refusal in _LINK_RULES:
        if broken(given, given.get('kind', 'any')):
            raise ValueError(refusal.format(written=writes[0] if writes else ''))
    compiled: dict[str, Any] = {'kinds': _kinds_read(given), 'direction': 'out' if writes else given.get('direction', 'both')}
    compiled.update({name: given[name] for name in (*_WRITES, 'owner', 'items', 'occurrences') if name in given})
    if given.get('absent'):
        compiled['absent'] = True
    return MappingProxyType(compiled), public


# The rules that span the keys of one link condition, in the order a refusal names them: whether the keys
# given, with the kind they name, break the rule, and what the refusal then says.
_LINK_RULES: tuple[tuple[Callable[[Mapping[str, Any], str], bool], str], ...] = (
    (lambda given, kind: 'status' in given and 'resolution' in given,
     'a citation has a status and a written link a resolution; name one of them'),
    (lambda given, kind: 'owner' in given and kind == 'replaces',
     'a replaces link is written nowhere, so it has no owner; owner describes cites, points_to and mentions'),
    (lambda given, kind: 'status' in given and kind not in ('cites', 'any'),
     'status describes a citation: use kind cites'),
    (lambda given, kind: 'resolution' in given and kind not in (*WRITTEN_KINDS, 'any'),
     'resolution describes a written link: use kind points_to or mentions'),
    (lambda given, kind: 'target_in' in given and not given['target_in'].startswith(vocabulary.DOCUMENT),
     'target_in names a document by its doc_ id'),
    (lambda given, kind: any(name in given for name in _WRITES) and given.get('direction', 'out') != 'out',
     '{written} describes links the record itself writes: use direction out or leave it out'),
    (lambda given, kind: bool(given.get('absent')) and bool(set(given) - {'kind', 'direction', 'absent'}),
     'absent takes only kind and direction'),
)


def _kinds_read(given: Mapping[str, Any]) -> tuple[str, ...]:
    """The link kinds a condition reads: the one it names, else those its other keys can describe."""
    kind = given.get('kind', 'any')
    if kind != 'any':
        return (kind,)
    if given.get('status') is not None:
        return ('cites',)
    if given.get('resolution') is not None:
        return WRITTEN_KINDS
    # Every kind but replaces is written in some text.
    return tuple(name for name in DEFAULT_LINK_KINDS if name != 'replaces') if 'owner' in given else DEFAULT_LINK_KINDS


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


def resolve_origin_workspace(projects, token: str, *, retained_origin) -> tuple[tuple[str, ...], str]:
    """A registered name selects its origins. A historical id selects that origin alone."""
    from daecore.workspace.identity import is_workspace_id
    from daecore.workspace.scope import resolve_selector

    text = token.strip()
    if text not in projects.registered:
        if is_workspace_id(text) and (text in projects.descriptors or retained_origin(text)):
            return (text,), projects.label(text)
        for key, label in projects.labels.items():
            if key not in projects.links and key not in projects.registered and text == label:
                return (key,), label
    entry = resolve_selector(projects.registry, text)
    return projects.originals(entry.workspace_id), projects.label(entry.workspace_id)
