"""Compile a written selection into `Filters`: each field checked by its shape in the read vocabulary,
then the rules that span fields."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from datetime import date
from types import MappingProxyType
from typing import Any

from daecore import read_vocabulary as vocabulary
from daecore.link_contract import DEFAULT_LINK_KINDS
from daecore.memory.filtering import FIELDS, FilterError, Filters
from daecore.storage.index.text_match import QueryError, QueryLimits, compile_query
from daecore.time_utils import UTC_CALENDAR, Calendar, DateSelection, civil_date

# The field that only shapes another's condition, by the field it shapes.
_PARTS = {row.part_of: row for row in FIELDS if row.part_of is not None}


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


def resolve_origin_workspace(registry, token: str, *, retained_origin) -> tuple[str, str]:
    """Resolve registration names or a full historical ID proved by retained memory."""
    from daecore.workspace.identity import is_workspace_id
    from daecore.workspace.scope import display_label, resolve_selector

    text = token.strip()
    if is_workspace_id(text) and registry.get(text) is None and retained_origin(text):
        return text, text
    entry = resolve_selector(registry, text)
    return entry.workspace_id, display_label(entry, registry)
