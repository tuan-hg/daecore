"""Closed evidence filters shared by exact reads and deliberate memory selection."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import Any

from daecore.classifier_facets import CLASSIFIER_FACETS
from daecore.memory.canonical.query_projection import padded_time_sql
from daecore.memory.records.authoring import model_key, model_key_sql
from daecore.storage.index.text_match import CompiledQuery, QueryError, QueryLimits, compile_query
from daecore.time_utils import UTC_CALENDAR, Calendar, DateSelection, civil_date


class FilterError(ValueError):
    """An unsupported filter, with the existing public error code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


CONTAINS_MAX_CHARS = 2_000

MATCH_MODES = ('all', 'any', 'phrase')

ID_PREFIXES = ('mem_', 'imp_', 'corp_')

STATES = ('current', 'retired', 'all')

FACETS = (*CLASSIFIER_FACETS, 'observation')

LIFECYCLES = ('active', 'dormant')

TIERS = ('short', 'long')

# Contributions a retained event records, by the public action naming them.
EVENT_ACTIONS: dict[str, tuple[str, ...]] = {
    'created': ('created',),
    'reaffirmed': ('reaffirmed',),
    'readopted': ('readopted',),
    'reinforced': ('reinforced',),
    'superseded': ('superseded',),
    'reverted': ('correction_reverted',),
    'cited': ('citations_changed',),
}
# A note keeps no history, so this action matches a memory's current notes by
# their last writer and write time; a withdrawn note no longer counts.
NOTE_ACTION = 'annotated'

CONTRIBUTION_ACTIONS = ('created', 'reaffirmed', 'readopted', 'reinforced', NOTE_ACTION, 'superseded', 'reverted',
                        'cited')

_FILTER_KEYS = frozenset({
    'id_prefix', 'state', 'created_by', 'contributed_by', 'source_provider',
    'recorded_from', 'recorded_to', 'label', 'strict', 'scored', 'lifecycle', 'tier', 'origin_workspace',
    'contains', 'match', 'links', 'archived',
})
# Selectors answered by the optional classifier; they never decide erasure membership.
CLASSIFIER_FILTER_KEYS = frozenset({'label', 'strict', 'scored'})

_ATTRIBUTION_KEYS = frozenset({'client', 'model'})

_CONTRIBUTION_KEYS = _ATTRIBUTION_KEYS | {'action', 'from', 'to'}

EVENT_TYPE_ACTION = {
    event_type: action for action, event_types in EVENT_ACTIONS.items() for event_type in event_types
}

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

    id_prefixes: tuple[str, ...] = ID_PREFIXES
    state: str = 'current'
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
    # The compiled links filter (see compile_links): memory whose
    # citations, written links or corrections match, or with ``absent`` none.
    links: dict[str, Any] | None = None
    # Passages of archived (sealed) documents join the source lane, and the
    # statistics' written links resolve against archived documents too.
    # Ordinary reads leave them out.
    archived: bool = False
    public: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for name in ('created_by', 'contributed_by', 'links', 'public'):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _freeze(value))

    @property
    def wants_memory(self) -> bool:
        return any(prefix in self.id_prefixes for prefix in ('mem_', 'imp_'))

    @property
    def wants_corpus(self) -> bool:
        return 'corp_' in self.id_prefixes and self.memory_only_filter is None

    @property
    def lanes(self) -> tuple[str, ...]:
        """The id prefixes this population selects.

        A filter no corpus occurrence could carry leaves that lane out of the
        question entirely, so naming it would claim source passages were
        considered. A lane that was asked for but could not be opened stays
        named here and is explained by its own notice instead.
        """
        if self.wants_corpus or 'corp_' not in self.id_prefixes:
            return self.id_prefixes
        return tuple(prefix for prefix in self.id_prefixes if prefix != 'corp_')

    @property
    def memory_only_filter(self) -> str | None:
        """The first supplied filter no corpus occurrence could ever match.

        Occurrences are always current and carry no creator, contributor,
        lifecycle or tier, so a predicate on those leaves that lane out.
        """
        for name, excludes in (
            ('state: retired', self.state == 'retired'),
            ('created_by', self.created_by is not None),
            ('contributed_by', self.contributed_by is not None),
            ('lifecycle', self.lifecycle is not None),
            ('tier', self.tier is not None),
            ('links', self.links is not None),
        ):
            if excludes:
                return name
        return None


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


def _attribution(raw: Any, name: str, allowed: frozenset[str],
                 calendar: Calendar) -> tuple[dict[str, Any], DateSelection | None]:
    if not isinstance(raw, dict) or not raw:
        raise FilterError('invalid_filter', f'{name} must be an object with at least one predicate field')
    unknown = set(raw) - allowed
    if unknown:
        raise FilterError('invalid_filter', f'{name} carries unknown field(s): ' + ', '.join(sorted(map(str, unknown))))
    out: dict[str, Any] = {}
    for key in ('client', 'model'):
        if key in raw:
            out[key] = None if raw[key] is None else _text(raw[key], f'{name}.{key}')
    if 'action' in raw:
        action = raw['action']
        if not isinstance(action, str) or action not in CONTRIBUTION_ACTIONS:
            raise FilterError('invalid_filter', f'{name}.action must be one of ' + ', '.join(CONTRIBUTION_ACTIONS))
        out['action'] = action
    days = _days(raw, ('from', 'to'), lambda key: f'{name}.{key}')
    selection = calendar.select(days.get('from'), days.get('to')) if days else None
    hull = (selection and selection.hull) or (None, None)
    out.update({key: bound for key, bound in zip(('from', 'to'), hull, strict=True) if key in days})
    return out, selection


def compile_filters(raw: Any, *, resolve_workspace, calendar: Calendar | None = None) -> Filters:
    """Validate the closed public filter shape; ``resolve_workspace`` maps a public name.

    ``calendar`` resolves date filters: an agent's request passes the one it
    captured, and other callers select UTC days.
    """
    if calendar is None:
        calendar = UTC_CALENDAR
    if raw is None:
        return Filters()
    if not isinstance(raw, dict):
        raise FilterError('invalid_filter', 'filters must be an object')
    unknown = set(raw) - _FILTER_KEYS
    if unknown:
        raise FilterError('invalid_filter', 'filters carry unknown field(s): ' + ', '.join(sorted(map(str, unknown))))
    values: dict[str, Any] = {}
    public: dict[str, Any] = {}
    if 'id_prefix' in raw:
        prefixes = raw['id_prefix']
        if (
            not isinstance(prefixes, list) or not prefixes
            or any(prefix not in ID_PREFIXES for prefix in prefixes)
            or len(set(prefixes)) != len(prefixes)
        ):
            raise FilterError('invalid_filter', 'id_prefix must be a nonempty subset of mem_, imp_, corp_')
        values['id_prefixes'] = tuple(prefix for prefix in ID_PREFIXES if prefix in prefixes)
        public['id_prefix'] = list(values['id_prefixes'])
    if 'state' in raw:
        if raw['state'] not in STATES:
            raise FilterError('invalid_filter', 'state must be current, retired, or all')
        values['state'] = raw['state']
        public['state'] = raw['state']
    if 'created_by' in raw:
        values['created_by'], _ = _attribution(raw['created_by'], 'created_by', _ATTRIBUTION_KEYS, calendar)
        public['created_by'] = dict(values['created_by'])
    if 'contributed_by' in raw:
        values['contributed_by'], values['contributed'] = _attribution(
            raw['contributed_by'], 'contributed_by', _CONTRIBUTION_KEYS, calendar)
        public['contributed_by'] = dict(values['contributed_by'])
    if 'source_provider' in raw:
        values['source_provider'] = _text(raw['source_provider'], 'source_provider')
        public['source_provider'] = values['source_provider']
    days = _days(raw, ('recorded_from', 'recorded_to'), str)
    if days:
        values['recorded'] = calendar.select(days.get('recorded_from'), days.get('recorded_to'))
        hull = values['recorded'].hull or (None, None)
        for key, bound in zip(('recorded_from', 'recorded_to'), hull, strict=True):
            if key in days:
                values[key] = bound
                public[key] = raw[key]
    if 'label' in raw:
        if raw['label'] not in FACETS:
            raise FilterError('invalid_filter', 'label must be one of ' + ', '.join(FACETS))
        values['label'] = raw['label']
        public['label'] = raw['label']
    if 'strict' in raw:
        if not isinstance(raw['strict'], bool):
            raise FilterError('invalid_filter', 'strict must be true or false')
        values['strict'] = raw['strict']
        public['strict'] = raw['strict']
    if 'scored' in raw:
        if not isinstance(raw['scored'], bool):
            raise FilterError('invalid_filter', 'scored must be true or false')
        values['scored'] = raw['scored']
        public['scored'] = raw['scored']
    if values.get('scored') is False and 'label' in values and values.get('strict', True):
        raise FilterError(
            'invalid_filter',
            'scored: false cannot combine with a label under the strict cut, which only scored records '
            'can match; use strict: false to match unscored records by their stored labels',
        )
    if 'lifecycle' in raw:
        if raw['lifecycle'] not in LIFECYCLES:
            raise FilterError('invalid_filter', 'lifecycle must be active or dormant')
        values['lifecycle'] = raw['lifecycle']
        public['lifecycle'] = raw['lifecycle']
    if 'tier' in raw:
        if raw['tier'] not in TIERS:
            raise FilterError('invalid_filter', 'tier must be short or long')
        values['tier'] = raw['tier']
        public['tier'] = raw['tier']
    if 'origin_workspace' in raw:
        name = _text(raw['origin_workspace'], 'origin_workspace')
        values['origin_workspace'] = resolve_workspace(name)
        public['origin_workspace'] = name
    mode = raw.get('match')
    if mode is not None and mode not in MATCH_MODES:
        raise FilterError('invalid_filter', 'match must be one of ' + ', '.join(MATCH_MODES))
    words = raw.get('contains')
    # Omitted, null or blank words filter nothing, and `match` then has none to shape.
    if words is not None and not (isinstance(words, str) and not words.strip()):
        text = _text(words, 'contains', limit=CONTAINS_MAX_CHARS)
        try:
            values['query'] = compile_query(text, mode=mode or 'all', limits=QueryLimits(CONTAINS_MAX_CHARS))
        except QueryError as exc:
            raise FilterError('invalid_filter', str(exc)) from exc
        public.update(contains=text, match=values['query'].mode)
    if 'links' in raw:
        try:
            values['links'] = compile_links(raw['links'])
        except ValueError as exc:
            raise FilterError('invalid_filter', f'links: {exc}') from exc
        public['links'] = dict(values['links'])
    if 'archived' in raw:
        if not isinstance(raw['archived'], bool):
            raise FilterError('invalid_filter', 'archived must be true or false')
        values['archived'] = raw['archived']
        public['archived'] = raw['archived']
    compiled = Filters(public=public, **values)
    if not compiled.wants_memory and not compiled.wants_corpus:
        raise FilterError(
            'invalid_filter',
            f'id_prefix corp_ alone cannot combine with {compiled.memory_only_filter}, which only '
            'memory carries; drop that filter or include mem_ and imp_',
        )
    if compiled.archived and not compiled.wants_corpus:
        raise FilterError(
            'invalid_filter',
            f'archived applies only to source passages, which {compiled.memory_only_filter or "id_prefix"} '
            'leaves out',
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


def scored_sql(*, version_expr: str, tau_expr: str, posterior_expr, posterior_type_expr) -> tuple[str, list[Any]]:
    """SQL for complete numeric scores on a current-contract label.

    The caller first selects the full inference contract. These checks keep
    the SQL cut consistent with ``strong_facets`` on the displayed scores.
    Never null, so its negation selects exactly the rows it excludes.
    """
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    # json_type preserves the distinction between numbers and JSON booleans,
    # which json_extract alone loses. The inclusive range excludes nonfinite
    # values; COALESCE makes missing scores false even under NOT.
    qualified = ' AND '.join(
        f"({posterior_type_expr(role)} IN ('integer', 'real') AND {posterior_expr(role)} BETWEEN 0 AND 1)"
        for role in CLASSIFIER_BUNDLE.contract_tau
    )
    return (
        f"COALESCE(({version_expr} = ? AND typeof({tau_expr}) = 'text' AND {tau_expr} <> '' AND {qualified}), 0)",
        [CLASSIFIER_BUNDLE.classifier_version],
    )


def strong_facet_sql(
    facet: str, *, version_expr: str, tau_expr: str, posterior_expr, posterior_type_expr,
) -> tuple[str, list[Any]]:
    """SQL for the contract cut of one facet over a scored row.

    ``observation`` is a scored row that clears no facet.
    ``posterior_expr(role)`` renders one stored posterior.
    """
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    thresholds = CLASSIFIER_BUNDLE.contract_tau
    scored, params = scored_sql(version_expr=version_expr, tau_expr=tau_expr, posterior_expr=posterior_expr,
                                 posterior_type_expr=posterior_type_expr)
    if facet == 'observation':
        clears = ' OR '.join(f'{posterior_expr(role)} >= ?' for role in thresholds)
        return f'({scored} AND NOT ({clears}))', [*params, *thresholds.values()]
    return f'({scored} AND {posterior_expr(facet)} >= ?)', [*params, thresholds[facet]]


LINK_TYPES = ('cites', 'links_to', 'replaced_by', 'any')

LINK_DIRECTIONS = ('out', 'in', 'both')

CITATION_STATUSES = ('current', 'modified', 'stale', 'unresolved')

_LINK_KEYS = frozenset({'type', 'direction', 'status', 'moved', 'absent'})


def compile_links(raw: Any) -> dict[str, Any]:
    """The closed links filter with its defaults; ValueError names what is wrong.

    ``type`` (default any) and ``direction`` (default out) select the links; a
    record matches when it has one, or with ``absent`` when it has none.
    ``status`` and ``moved`` describe a citation the memory makes itself.
    """
    if not isinstance(raw, dict):
        raise ValueError('links must be an object')
    unknown = set(raw) - _LINK_KEYS
    if unknown:
        raise ValueError('unknown field(s): ' + ', '.join(sorted(map(str, unknown))))
    kind, direction = raw.get('type', 'any'), raw.get('direction', 'out')
    if kind not in LINK_TYPES:
        raise ValueError('type must be one of ' + ', '.join(LINK_TYPES))
    if direction not in LINK_DIRECTIONS:
        raise ValueError('direction must be one of ' + ', '.join(LINK_DIRECTIONS))
    status, moved, absent = raw.get('status'), raw.get('moved'), raw.get('absent', False)
    if status is not None and status not in CITATION_STATUSES:
        raise ValueError('status must be one of ' + ', '.join(CITATION_STATUSES))
    if moved is not None and moved is not True:
        raise ValueError('moved must be true')
    if not isinstance(absent, bool):
        raise ValueError('absent must be true or false')
    if (status is not None or moved) and (kind != 'cites' or direction != 'out'):
        raise ValueError(
            'status and moved describe a citation a memory makes: use type cites with direction out; '
            'a written link has no status until it is read, and inspect or explore_link show why one '
            'does not resolve',
        )
    if (status is not None or moved) and absent:
        raise ValueError('absent takes no status or moved')
    if status == 'unresolved' and moved:
        raise ValueError('an unresolved citation has no location to have moved to')
    compiled: dict[str, Any] = {'type': kind, 'direction': direction}
    if status is not None:
        compiled['status'] = status
    if moved:
        compiled['moved'] = True
    if absent:
        compiled['absent'] = True
    return compiled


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
        else:
            clauses.append(f'{expression} = ?')
            params.append(predicate[key])
    return clauses, params


def requires_labels(filters: Filters) -> bool:
    """Whether answering this explicit filter requires readable classifier labels."""
    return filters.label is not None or filters.scored is not None or 'strict' in filters.public


def label_expressions(alias: str = 'label') -> dict:
    """The score columns of a label already selected under the current contract."""
    return {
        'version_expr': f'{alias}.classifier_version',
        'tau_expr': f'{alias}.tau_version',
        'posterior_expr': lambda role: f"json_extract({alias}.posteriors, '$.{role}')",
        'posterior_type_expr': lambda role: f"json_type({alias}.posteriors, '$.{role}')",
    }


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
    prefixes = [prefix for prefix in filters.id_prefixes if prefix != 'corp_']
    origins = {'mem_': 'authored', 'imp_': 'imported'}
    clauses.append('r.origin IN (' + ','.join('?' for _ in prefixes) + ')')
    params.extend(origins[prefix] for prefix in prefixes)
    if filters.state == 'current':
        clauses.append('r.invalid_at IS NULL AND r.superseded_by IS NULL AND r.pending_winner_for IS NULL')
    elif filters.state == 'retired':
        clauses.append('NOT (r.invalid_at IS NULL AND r.superseded_by IS NULL AND r.pending_winner_for IS NULL)')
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
        clauses.append("json_extract(rec.payload, '$.metadata._daecore_source_kind') = ?")
        params.append(filters.source_provider)
    if filters.origin_workspace is not None:
        clauses.append(workspace_origin_sql())
        params.extend((filters.origin_workspace, filters.origin_workspace))
    if filters.lifecycle is not None:
        # Attention is derived from the stored deadline; mirrored records have
        # none and are inapplicable rather than active or dormant. Deadlines
        # are stored times, so they compare through the same fixed-precision
        # key as the read instant.
        dormant_key = padded_time_sql('rec.dormant_at')
        clauses.append("rec.origin = 'authored' AND rec.dormant_at IS NOT NULL")
        clauses.append(f'{dormant_key} > ?' if filters.lifecycle == 'active' else f'{dormant_key} <= ?')
        params.append(now_text)
    if filters.tier is not None:
        # Tier is derived the way the lifecycle engine derives it: long while
        # an automatic long period is still running at the instant of the
        # read. Mirrored records have no tier, and a stored tier mode this
        # build cannot interpret has none either.
        clauses.append("rec.origin = 'authored' AND rec.tier_mode = 'auto'")
        long_now = ("(rec.auto_long_until IS NOT NULL AND "
                    f"{padded_time_sql('rec.auto_long_until')} > ?)")
        clauses.append(long_now if filters.tier == 'long' else 'NOT ' + long_now)
        params.append(now_text)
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


def _contribution_sql(filters: Filters, *, database: str) -> tuple[str, list[Any]]:
    """True when ``rec`` has one contribution meeting every ``contributed_by`` field:
    a retained event or, for ``annotated``, a current note."""
    predicate = filters.contributed_by
    action = predicate.get('action')
    sources: list[str] = []
    params: list[Any] = []
    if action != NOTE_ACTION:
        inner, inner_params = _attribution_sql(_EVENT_FIELD, predicate)
        event_types = EVENT_ACTIONS[action] if action else tuple(EVENT_TYPE_ACTION)
        inner.append('e.event_type IN (' + ','.join('?' for _ in event_types) + ')')
        inner_params.extend(event_types)
        if filters.contributed is not None:
            clause, clause_params = filters.contributed.sql(padded_time_sql('e.created_at'))
            inner.append(clause)
            inner_params.extend(clause_params)
        sources.append(f'EXISTS (SELECT 1 FROM {database}.events e WHERE e.record_id = rec.id'
                       + ''.join(' AND ' + clause for clause in inner) + ')')
        params.extend(inner_params)
    if action in (None, NOTE_ACTION):
        inner, inner_params = _attribution_sql(_NOTE_FIELD, predicate)
        if filters.contributed is not None:
            clause, clause_params = filters.contributed.sql(padded_time_sql(note_field('at')))
            inner.append(clause)
            inner_params.extend(clause_params)
        sources.append(f"EXISTS (SELECT 1 FROM {note_rows('rec.payload')}"
                       + (' WHERE ' + ' AND '.join(inner) if inner else '') + ')')
        params.extend(inner_params)
    return '(' + ' OR '.join(sources) + ')', params
