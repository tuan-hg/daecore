"""Exact metadata reads: one filter compiler and one eligible population owner.

``browse`` lists exact matching records in recorded-time order and
``fetch_stats`` counts the same population by closed coordinates. Neither
scores, ranks, credits, infers, or reuses relevance state: both read compact
metadata under the snapshots the chronology reads already use, and every
value a caller supplies filters metadata only.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from typing import Any

from daecore.memory.canonical.query_projection import (
    RECORDS_QUERY_WORDS,
    padded_time_sql,
    records_phrase_query,
)
from daecore.memory.records.authoring import model_key, model_key_sql
from daecore.retrieval.presentation import evidence_roles
from daecore.server.reads.dating import (
    RECORDED,
    STORED_BASIS_SQL,
    dated_sql,
    passage_basis,
    sort_key_sql,
)
from daecore.server.reads.pagination import (
    PageError,
    access_binding,
    date_bound,
    decode_cursor,
    digest,
    encode_cursor,
)
from daecore.time_utils import sortable_time

PAGE_SIZE = 20
EXCERPT_CHARS = 240
CONTAINS_MAX_CHARS = 200
STATS_RECORD_CAP = 50_000
STATS_TIME_BUDGET_SECONDS = 5.0
STATS_GROUPS_MAX = 100
STATS_PROGRESS_OPS = 1_000
ID_PREFIXES = ('mem_', 'imp_', 'corp_')
STATES = ('current', 'retired', 'all')
ORDERS = ('recorded_desc', 'recorded_asc')
FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure', 'observation')
LIFECYCLES = ('active', 'dormant')
TIERS = ('short', 'long')
# Contribution actions name the retained event types they stand for.
ACTIONS: dict[str, tuple[str, ...]] = {
    'created': ('created',),
    'reaffirmed': ('reaffirmed',),
    'reinforced': ('reinforced',),
    'annotated': ('annotated', 'annotation_edited', 'annotation_withdrawn'),
    'superseded': ('superseded',),
    'reverted': ('correction_reverted',),
    'cited': ('citations_changed',),
}
GROUP_DIMENSIONS = (
    'record_type', 'creator_client', 'creator_model', 'contributor_client',
    'contributor_model', 'contributor_action', 'source_provider', 'facet',
    'strict_facet', 'lifecycle', 'tier', 'origin_workspace',
)
GROUP_DIMENSIONS_MAX = 2
_CONTRIBUTOR_DIMENSIONS = frozenset({'contributor_client', 'contributor_model', 'contributor_action'})
_FILTER_KEYS = frozenset({
    'id_prefix', 'state', 'created_by', 'contributed_by', 'source_provider',
    'recorded_from', 'recorded_to', 'facet', 'strict', 'scored', 'lifecycle', 'tier', 'origin_workspace',
    'contains', 'links',
})
_ATTRIBUTION_KEYS = frozenset({'client', 'model'})
_CONTRIBUTION_KEYS = _ATTRIBUTION_KEYS | {'action', 'from', 'to'}
_EVENT_TYPE_ACTION = {
    event_type: action for action, event_types in ACTIONS.items() for event_type in event_types
}
_INAPPLICABLE = 'inapplicable'


class BrowseError(ValueError):
    """A metadata read cannot be served as asked; ``code`` is stable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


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
    facet: str | None = None
    # The cut a facet filter selects with: the pinned classifier's contract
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
    # One exact word sequence the body must carry, decided by the memory text
    # index's own tokenizer. Source passages are indexed for keywords without
    # word positions, so they cannot answer it and their lane is not read.
    contains: str | None = None
    # The compiled links filter (see browse_links.compile_links): memory whose
    # citations, written links or corrections match, or with ``absent`` none.
    links: dict[str, Any] | None = None
    public: dict[str, Any] = field(default_factory=dict)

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
        lifecycle or tier, and their keyword index holds no word positions,
        so a predicate on any of those leaves that lane out of the read.
        """
        for name, excludes in (
            ('state: retired', self.state == 'retired'),
            ('created_by', self.created_by is not None),
            ('contributed_by', self.contributed_by is not None),
            ('lifecycle', self.lifecycle is not None),
            ('tier', self.tier is not None),
            ('contains', self.contains is not None),
            ('links', self.links is not None),
        ):
            if excludes:
                return name
        return None



def _text(value: Any, name: str, *, limit: int = 200) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise BrowseError('invalid_filter', f'{name} must be non-empty text of at most {limit} characters')
    return value.strip()


def _attribution(raw: Any, name: str, allowed: frozenset[str]) -> dict[str, Any]:
    if not isinstance(raw, dict) or not raw:
        raise BrowseError('invalid_filter', f'{name} must be an object with at least one predicate field')
    unknown = set(raw) - allowed
    if unknown:
        raise BrowseError('invalid_filter', f'{name} carries unknown field(s): ' + ', '.join(sorted(map(str, unknown))))
    out: dict[str, Any] = {}
    for key in ('client', 'model'):
        if key in raw:
            out[key] = None if raw[key] is None else _text(raw[key], f'{name}.{key}')
    if 'action' in raw:
        action = raw['action']
        if not isinstance(action, str) or action not in ACTIONS:
            raise BrowseError('invalid_filter', f'{name}.action must be one of ' + ', '.join(ACTIONS))
        out['action'] = action
    for key, upper in (('from', False), ('to', True)):
        if key in raw:
            try:
                bound = date_bound(raw[key], upper=upper)
            except ValueError as exc:
                raise BrowseError('invalid_filter', f'{name}.{key}: {exc}') from exc
            if bound is None:
                raise BrowseError('invalid_filter', f'{name}.{key} must be a date')
            out[key] = bound
    if out.get('from') and out.get('to') and out['from'] > out['to']:
        raise BrowseError('invalid_filter', f'{name}.from must not be after {name}.to')
    return out


def compile_filters(raw: Any, *, resolve_workspace) -> Filters:
    """Validate the closed public filter shape; ``resolve_workspace`` maps a public name."""
    if raw is None:
        return Filters()
    if not isinstance(raw, dict):
        raise BrowseError('invalid_filter', 'filters must be an object')
    unknown = set(raw) - _FILTER_KEYS
    if unknown:
        raise BrowseError('invalid_filter', 'filters carry unknown field(s): ' + ', '.join(sorted(map(str, unknown))))
    values: dict[str, Any] = {}
    public: dict[str, Any] = {}
    if 'id_prefix' in raw:
        prefixes = raw['id_prefix']
        if (
            not isinstance(prefixes, list) or not prefixes
            or any(prefix not in ID_PREFIXES for prefix in prefixes)
            or len(set(prefixes)) != len(prefixes)
        ):
            raise BrowseError('invalid_filter', 'id_prefix must be a nonempty subset of mem_, imp_, corp_')
        values['id_prefixes'] = tuple(prefix for prefix in ID_PREFIXES if prefix in prefixes)
        public['id_prefix'] = list(values['id_prefixes'])
    if 'state' in raw:
        if raw['state'] not in STATES:
            raise BrowseError('invalid_filter', 'state must be current, retired, or all')
        values['state'] = raw['state']
        public['state'] = raw['state']
    if 'created_by' in raw:
        values['created_by'] = _attribution(raw['created_by'], 'created_by', _ATTRIBUTION_KEYS)
        public['created_by'] = dict(values['created_by'])
    if 'contributed_by' in raw:
        values['contributed_by'] = _attribution(raw['contributed_by'], 'contributed_by', _CONTRIBUTION_KEYS)
        public['contributed_by'] = dict(values['contributed_by'])
    if 'source_provider' in raw:
        values['source_provider'] = _text(raw['source_provider'], 'source_provider')
        public['source_provider'] = values['source_provider']
    for key, upper in (('recorded_from', False), ('recorded_to', True)):
        if key in raw:
            try:
                bound = date_bound(raw[key], upper=upper)
            except ValueError as exc:
                raise BrowseError('invalid_filter', f'{key}: {exc}') from exc
            if bound is None:
                raise BrowseError('invalid_filter', f'{key} must be a date')
            values[key] = bound
            public[key] = raw[key]
    if values.get('recorded_from') and values.get('recorded_to') and values['recorded_from'] > values['recorded_to']:
        raise BrowseError('invalid_filter', 'recorded_from must not be after recorded_to')
    if 'facet' in raw:
        if raw['facet'] not in FACETS:
            raise BrowseError('invalid_filter', 'facet must be one of ' + ', '.join(FACETS))
        values['facet'] = raw['facet']
        public['facet'] = raw['facet']
    if 'strict' in raw:
        if not isinstance(raw['strict'], bool):
            raise BrowseError('invalid_filter', 'strict must be true or false')
        values['strict'] = raw['strict']
        public['strict'] = raw['strict']
    if 'scored' in raw:
        if not isinstance(raw['scored'], bool):
            raise BrowseError('invalid_filter', 'scored must be true or false')
        values['scored'] = raw['scored']
        public['scored'] = raw['scored']
    if values.get('scored') is False and 'facet' in values and values.get('strict', True):
        raise BrowseError(
            'invalid_filter',
            'scored: false cannot combine with a facet under the strict cut, which only scored records '
            'can match; use strict: false to match unscored records by their stored labels',
        )
    if 'lifecycle' in raw:
        if raw['lifecycle'] not in LIFECYCLES:
            raise BrowseError('invalid_filter', 'lifecycle must be active or dormant')
        values['lifecycle'] = raw['lifecycle']
        public['lifecycle'] = raw['lifecycle']
    if 'tier' in raw:
        if raw['tier'] not in TIERS:
            raise BrowseError('invalid_filter', 'tier must be short or long')
        values['tier'] = raw['tier']
        public['tier'] = raw['tier']
    if 'origin_workspace' in raw:
        name = _text(raw['origin_workspace'], 'origin_workspace')
        values['origin_workspace'] = resolve_workspace(name)
        public['origin_workspace'] = name
    if 'contains' in raw:
        text = _text(raw['contains'], 'contains', limit=CONTAINS_MAX_CHARS)
        if not RECORDS_QUERY_WORDS.search(text):
            raise BrowseError('invalid_filter', 'contains must hold at least one word')
        values['contains'] = text
        public['contains'] = text
    if 'links' in raw:
        from daecore.server.reads.browse_links import compile_links

        try:
            values['links'] = compile_links(raw['links'])
        except ValueError as exc:
            raise BrowseError('invalid_filter', f'links: {exc}') from exc
        public['links'] = dict(values['links'])
    compiled = Filters(public=public, **values)
    if not compiled.wants_memory and not compiled.wants_corpus:
        raise BrowseError(
            'invalid_filter',
            f'id_prefix corp_ alone cannot combine with {compiled.memory_only_filter}, which only '
            'memory carries; drop that filter or include mem_ and imp_',
        )
    return compiled


def compile_group_by(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        raw = [raw]
    if (
        not isinstance(raw, list) or not raw
        or any(dimension not in GROUP_DIMENSIONS for dimension in raw)
        or len(set(raw)) != len(raw)
    ):
        raise BrowseError('invalid_group', 'group_by must name distinct dimensions from ' + ', '.join(GROUP_DIMENSIONS))
    if len(raw) > GROUP_DIMENSIONS_MAX:
        raise BrowseError('group_cardinality', f'group_by accepts at most {GROUP_DIMENSIONS_MAX} dimensions')
    return tuple(raw)


# --------------------------------------------------------------------------
# Cursors: signed with the process secret; positions are (recorded key, id)
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Memory lane: records joined to their eligibility projection
# --------------------------------------------------------------------------


def _attribution_sql(alias: str, predicate: dict[str, Any]) -> tuple[list[str], list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    for key in ('client', 'model'):
        if key not in predicate:
            continue
        expression = f"json_extract({alias}.payload, '$.metadata.{key}')"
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


def _scored_sql(*, version_expr: str, tau_expr: str, posterior_expr, posterior_type_expr) -> tuple[str, list[Any]]:
    """SQL for a row the current classifier scored: it stamped the row with
    both artifact identities and every facet's posterior, so the rule
    ``strong_facets`` applies. Never null, so its negation selects exactly
    the rows it excludes.
    """
    from daecore.inference.roles.classifier import CLASSIFIER_BUNDLE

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


def _strong_facet_sql(
    facet: str, *, version_expr: str, tau_expr: str, posterior_expr, posterior_type_expr,
) -> tuple[str, list[Any]]:
    """SQL for the contract cut of one facet over a scored row.

    ``observation`` is a scored row that clears no facet.
    ``posterior_expr(role)`` renders one stored posterior.
    """
    from daecore.inference.roles.classifier import CLASSIFIER_BUNDLE

    thresholds = CLASSIFIER_BUNDLE.contract_tau
    scored, params = _scored_sql(version_expr=version_expr, tau_expr=tau_expr, posterior_expr=posterior_expr,
                                 posterior_type_expr=posterior_type_expr)
    if facet == 'observation':
        clears = ' OR '.join(f'{posterior_expr(role)} >= ?' for role in thresholds)
        return f'({scored} AND NOT ({clears}))', [*params, *thresholds.values()]
    return f'({scored} AND {posterior_expr(facet)} >= ?)', [*params, thresholds[facet]]


def _corpus_chunk_sql(render) -> tuple[str, list[Any]]:
    """Apply one strict-cut renderer to the chunk stamp behind a corpus occurrence."""
    inner, params = render(
        version_expr='ch.classifier_version',
        tau_expr='ch.tau_version',
        posterior_expr=lambda role: f"json_extract(ch.facet_posteriors, '$.{role}')",
        posterior_type_expr=lambda role: f"json_type(ch.facet_posteriors, '$.{role}')",
    )
    return f'EXISTS (SELECT 1 FROM chunks ch WHERE ch.id = c.id AND {inner})', params


def _corpus_facet_sql(facet: str) -> tuple[str, list[Any]]:
    return _corpus_chunk_sql(lambda **kwargs: _strong_facet_sql(facet, **kwargs))


def _memory_predicate(filters: Filters, *, consent: dict, now_text: str,
                      database: str = 'main', link_scopes=(), link_roots=None) -> tuple[str, list[Any]]:
    from daecore.memory.policy import canonical_selection_sql

    eligibility, eligible_params = canonical_selection_sql(consent, database=database)
    clauses = [f'({eligibility})']
    params: list[Any] = list(eligible_params)
    prefixes = [prefix for prefix in filters.id_prefixes if prefix != 'corp_']
    origins = {'mem_': 'authored', 'imp_': 'imported'}
    clauses.append('rec.origin IN (' + ','.join('?' for _ in prefixes) + ')')
    params.extend(origins[prefix] for prefix in prefixes)
    if filters.state == 'current':
        clauses.append('rec.invalid_at IS NULL AND rec.superseded_by IS NULL')
    elif filters.state == 'retired':
        clauses.append('NOT (rec.invalid_at IS NULL AND rec.superseded_by IS NULL)')
    if filters.recorded_from is not None:
        clauses.append(f'{_RECORDED_KEY} >= ?')
        params.append(filters.recorded_from)
    if filters.recorded_to is not None:
        clauses.append(f'{_RECORDED_KEY} <= ?')
        params.append(filters.recorded_to)
    stamp = {
        'version_expr': "json_extract(rec.payload, '$.classifier_version')",
        'tau_expr': "json_extract(rec.payload, '$.tau_version')",
        'posterior_expr': lambda role: f"json_extract(rec.payload, '$.facet_posteriors.{role}')",
        'posterior_type_expr': lambda role: f"json_type(rec.payload, '$.facet_posteriors.{role}')",
    }
    if filters.facet is not None and filters.strict:
        strong, strong_params = _strong_facet_sql(filters.facet, **stamp)
        clauses.append(strong)
        params.extend(strong_params)
    elif filters.facet is not None:
        clauses.append('EXISTS (SELECT 1 FROM json_each(rec.content_types) ct WHERE ct.value = ?)')
        params.append(filters.facet)
    if filters.scored is not None:
        scored, scored_params = _scored_sql(**stamp)
        clauses.append(scored if filters.scored else f'NOT {scored}')
        params.extend(scored_params)
    if filters.source_provider is not None:
        clauses.append("json_extract(rec.payload, '$.metadata._daecore_source_kind') = ?")
        params.append(filters.source_provider)
    if filters.origin_workspace is not None:
        clauses.append("json_extract(rec.payload, '$.workspace_id') = ?")
        params.append(filters.origin_workspace)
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
        # Tier is derived the way the lifecycle engine derives it: pinned
        # long, or an automatic long period still running at the instant of
        # the read; mirrored records have no tier and are inapplicable.
        clauses.append("rec.origin = 'authored' AND rec.tier_mode IS NOT NULL")
        long_now = ("(rec.tier_mode = 'pinned_long' OR (rec.auto_long_until IS NOT NULL AND "
                    f"{padded_time_sql('rec.auto_long_until')} > ?))")
        clauses.append(long_now if filters.tier == 'long' else 'NOT ' + long_now)
        params.append(now_text)
    if filters.created_by is not None:
        inner, inner_params = _attribution_sql('e', filters.created_by)
        clauses.append(
            f"EXISTS (SELECT 1 FROM {database}.events e WHERE e.record_id = rec.id AND e.event_type = 'created'"
            + ''.join(' AND ' + clause for clause in inner) + ')'
        )
        params.extend(inner_params)
    if filters.contributed_by is not None:
        predicate = filters.contributed_by
        inner, inner_params = _attribution_sql('e', predicate)
        event_types = ACTIONS[predicate['action']] if 'action' in predicate else tuple(_EVENT_TYPE_ACTION)
        inner.append('e.event_type IN (' + ','.join('?' for _ in event_types) + ')')
        inner_params.extend(event_types)
        if 'from' in predicate:
            inner.append(f"{padded_time_sql('e.created_at')} >= ?")
            inner_params.append(predicate['from'])
        if 'to' in predicate:
            inner.append(f"{padded_time_sql('e.created_at')} <= ?")
            inner_params.append(predicate['to'])
        clauses.append(
            f'EXISTS (SELECT 1 FROM {database}.events e WHERE e.record_id = rec.id'
            + ''.join(' AND ' + clause for clause in inner) + ')'
        )
        params.extend(inner_params)
    if filters.links is not None:
        from daecore.server.reads.browse_links import links_sql

        linked, linked_params = links_sql(filters.links, consent=consent, scopes=link_scopes, roots=link_roots or {})
        clauses.append(linked)
        params.extend(linked_params)
    return ' AND '.join(clauses), params


_RECORDED_KEY = 'r.timeline_at'
_MEMORY_COLUMNS = (
    f"rec.id, rec.origin, rec.origin_subtype, rec.created_at, {_RECORDED_KEY} AS recorded_key, "
    "rec.invalid_at, rec.superseded_by, rec.pending_winner_for, "
    f"rec.content_types, {padded_time_sql('rec.dormant_at')} AS dormant_at, rec.tier_mode, "
    f"{padded_time_sql('rec.auto_long_until')} AS auto_long_until, "
    "json_extract(rec.payload, '$.workspace_id') AS workspace_id, "
    "json_extract(rec.payload, '$.metadata._daecore_source_kind') AS source_provider, "
    "json_extract(rec.payload, '$.classifier_version') AS classifier_version, "
    "json_extract(rec.payload, '$.tau_version') AS tau_version, "
    "json_extract(rec.payload, '$.facet_posteriors') AS facet_posteriors, "
    "(SELECT COUNT(*) FROM json_each(rec.payload, '$.citations')) AS citation_count"
)


def _memory_rows(reader, filters: Filters, *, consent: dict, now_text: str, order: str,
                 after: tuple[str, str] | None, limit: int | None, include_payload: bool = False,
                 link_read=None):
    if filters.links is not None and link_read is None:
        raise ValueError('a links filter requires the paired index and canonical snapshot')
    conn, scopes, roots = link_read if link_read is not None else (reader._connection(), (), {})
    database = 'canonical_memory' if link_read is not None else 'main'
    predicate, params = _memory_predicate(filters, consent=consent, now_text=now_text,
                                          database=database, link_scopes=scopes, link_roots=roots)
    direction = 'DESC' if order == 'recorded_desc' else 'ASC'
    if after is not None:
        comparison = '<' if direction == 'DESC' else '>'
        predicate += f' AND ({_RECORDED_KEY}, r.id) {comparison} (?, ?)'
        params.extend(after)
    # Chronology pages seek the time index. A phrase supplies its own small
    # candidate set, so make rowid lookups drive that query instead of scanning
    # the chronology and probing the text index once per unrelated record.
    if filters.contains is not None:
        # Match the same normalized word sequence that the body was indexed
        # with. CROSS JOIN keeps selective text hits as the outer loop even
        # before SQLite has collected statistics for a newly built store.
        relation = (f'{database}.records_fts CROSS JOIN {database}.record_queries r ON r.rowid = records_fts.rowid '
                    f'CROSS JOIN {database}.records rec ON rec.id = r.id')
        predicate = 'records_fts MATCH ? AND ' + predicate
        params.insert(0, records_phrase_query(filters.contains))
    else:
        relation = (f'{database}.record_queries r INDEXED BY idx_records_timeline '
                    f'CROSS JOIN {database}.records rec ON r.id = rec.id')
    sql = (
        f'SELECT {"rec.payload, " if include_payload else ""}{_MEMORY_COLUMNS} '
        f'FROM {relation} '
        f'WHERE {predicate} ORDER BY {_RECORDED_KEY} {direction}, r.id {direction}'
    )
    if limit is not None:
        sql += ' LIMIT ?'
        params.append(limit)
    return conn.execute(sql, tuple(params))


def _pending_classifications(reader, record_ids: list[str]) -> set[str]:
    """The page's records that still have a classification stage queued.

    One query for the page, like its creators: readiness is a per-record
    answer but never a per-record round trip.
    """
    if not record_ids:
        return set()
    conn = reader._connection()
    placeholders = ','.join('?' for _ in record_ids)
    return {
        str(row['record_id']) for row in conn.execute(
            f"SELECT record_id FROM projection_outbox WHERE op = 'classify' "
            f'AND record_id IN ({placeholders})',
            tuple(record_ids),
        )
    }


def read_creators(reader, record_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Earliest retained creation attribution for each id in a query snapshot.

    Missing events stay absent; unknown client/model values stay null. Errors
    propagate so each caller retains its own read-failure policy.
    """
    if not record_ids:
        return {}
    conn = reader._connection()
    placeholders = ','.join('?' for _ in record_ids)
    rows = conn.execute(
        "SELECT record_id, json_extract(payload, '$.metadata.client') AS client, "
        "json_extract(payload, '$.metadata.model') AS model FROM events "
        f"WHERE event_type = 'created' AND record_id IN ({placeholders}) ORDER BY rowid",
        tuple(record_ids),
    ).fetchall()
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        out.setdefault(str(row['record_id']), {'client': row['client'], 'model': row['model']})
    return out


def _lifecycle_and_tier(row, *, owned: bool, now_text: str) -> tuple[str, str]:
    """The derived attention and tier labels of one row at the read instant.

    Both are derived from stored deadlines by the lifecycle engine's own
    rule; mirrored records carry neither and are inapplicable.
    """
    from daecore.memory.records.lifecycle import tier_for_mode

    if not owned or row['dormant_at'] is None or row['tier_mode'] is None:
        return _INAPPLICABLE, _INAPPLICABLE
    lifecycle = 'active' if str(row['dormant_at']) > now_text else 'dormant'
    auto_long = row['auto_long_until'] is not None and str(row['auto_long_until']) > now_text
    return lifecycle, tier_for_mode(str(row['tier_mode']), auto_long=auto_long).value


def _memory_item(row, creators: dict[str, dict[str, Any]], record, *, pending: set[str],
                 now_text: str) -> dict[str, Any]:
    from daecore.memory.deferred_classification import classification_state
    from daecore.memory.records.schema import revision_is_current
    from daecore.storage.index.chunk_projection import decode_posteriors

    record_id = str(row['id'])
    current = revision_is_current(invalid_at=row['invalid_at'], superseded_by=row['superseded_by'],
                                  pending_winner_for=row['pending_winner_for'])
    owned = str(row['origin']) == 'authored'
    excerpt = record.content if record is not None else ''
    item: dict[str, Any] = {
        'id': record_id,
        'recorded_at': str(row['created_at']),
        'time_basis': RECORDED,
        'current': current,
        'content_types': json.loads(row['content_types']) if row['content_types'] else [],
        'roles': evidence_roles({
            'facet_posteriors': decode_posteriors(row['facet_posteriors']),
            'classifier_version': row['classifier_version'], 'tau_version': row['tau_version'],
        }),
        'excerpt': excerpt[:EXCERPT_CHARS],
        'shortened': len(excerpt) > EXCERPT_CHARS,
        'workspace_id': row['workspace_id'],
    }
    if not owned:
        item['source_provider'] = row['source_provider']
    if owned and record is not None:
        item['classification'] = classification_state(record, pending=pending.__contains__).value
        item['citations'] = int(row['citation_count'] or 0)
        item['lifecycle'], item['tier'] = _lifecycle_and_tier(row, owned=True, now_text=now_text)
    creator = creators.get(record_id)
    item['created_by'] = creator if creator is not None else {'client': None, 'model': None}
    return item


# --------------------------------------------------------------------------
# Corpus lane: current served occurrences of the selected workspaces
# --------------------------------------------------------------------------


def _corpus_predicate(filters: Filters, selection) -> tuple[list[str], list[Any]]:
    """The WHERE clauses a corpus page and its statistics share, over alias ``c``."""
    from daecore.retrieval.selection import ChunkSelection

    allowed = ChunkSelection.corpus() & ChunkSelection.workspaces(selection.workspace_ids)
    clauses = [f'({allowed.sql})']
    params: list[Any] = list(allowed.parameters)
    if filters.recorded_from is not None or filters.recorded_to is not None:
        # A passage known only by when it was first indexed has no date to bound.
        clauses.append(dated_sql('c'))
    if filters.recorded_from is not None:
        clauses.append('c.timeline_at >= ?')
        params.append(filters.recorded_from)
    if filters.recorded_to is not None:
        clauses.append('c.timeline_at <= ?')
        params.append(filters.recorded_to)
    if filters.facet is not None and filters.strict:
        strong, strong_params = _corpus_facet_sql(filters.facet)
        clauses.append(strong)
        params.extend(strong_params)
    elif filters.facet is not None:
        clauses.append('EXISTS (SELECT 1 FROM json_each(c.content_types) ct WHERE ct.value = ?)')
        params.append(filters.facet)
    if filters.scored is not None:
        scored, scored_params = _corpus_chunk_sql(_scored_sql)
        clauses.append(scored if filters.scored else f'NOT {scored}')
        params.extend(scored_params)
    if filters.source_provider is not None:
        clauses.append('c.source = ?')
        params.append(filters.source_provider)
    if filters.origin_workspace is not None:
        clauses.append('c.workspace_id = ?')
        params.append(filters.origin_workspace)
    return clauses, params


def _corpus_rows(searcher, selection, filters: Filters, *, order: str, after: tuple[str, str] | None, limit: int | None):
    from daecore.storage.index.payloads import hydrate_text_rows

    conn = searcher.conn
    direction = 'DESC' if order == 'recorded_desc' else 'ASC'
    # A passage orders by its own date, else its document's date; one known
    # only by when its revision was first indexed comes after every date.
    key = sort_key_sql('c', descending=direction == 'DESC')
    clauses, predicate_params = _corpus_predicate(filters, selection)
    params: list[Any] = [*predicate_params]
    if after is not None:
        comparison = '<' if direction == 'DESC' else '>'
        clauses.append(f'({key}, c.id) {comparison} (?, ?)')
        params.extend(after)
    page_sql = (
        f'SELECT c.id, {key} AS recorded_key, c.timeline_at, c.timeline_basis FROM search_occurrences c '
        f'WHERE {" AND ".join(clauses)} ORDER BY recorded_key {direction}, c.id {direction}'
    )
    if limit is not None:
        page_sql += ' LIMIT ?'
        params.append(limit)
    rows = conn.execute(
        f'WITH page AS MATERIALIZED ({page_sql}) '
        'SELECT c.id, c.content_ref, c.source, c.source_path, c.section_path, c.workspace_id, '
        'c.content_types, c.facet_posteriors, c.classifier_version, c.tau_version, '
        'page.timeline_at, page.timeline_basis, page.recorded_key, '
        f"{STORED_BASIS_SQL.format(alias='c')} AS stored_basis FROM page JOIN chunks c ON c.id = page.id "
        f'ORDER BY page.recorded_key {direction}, page.id {direction}',
        tuple(params),
    ).fetchall()
    return hydrate_text_rows(conn, rows)


def _corpus_item(row) -> dict[str, Any]:
    from daecore.storage.index.chunk_projection import decode_posteriors

    text = str(row.get('content') or '')
    types = row.get('content_types')
    if isinstance(types, str):
        types = json.loads(types)
    return {
        'id': str(row['id']),
        'recorded_at': row['timeline_at'],
        'time_basis': passage_basis(row['timeline_basis'], row['stored_basis']),
        'current': True,
        'content_types': list(types or []),
        'roles': evidence_roles({**row, 'facet_posteriors': decode_posteriors(row.get('facet_posteriors'))}),
        'excerpt': text[:EXCERPT_CHARS],
        'shortened': len(text) > EXCERPT_CHARS,
        'workspace_id': row['workspace_id'],
        'source_path': row['source_path'],
        'section_path': row['section_path'],
        'source_provider': row['source'],
    }


# --------------------------------------------------------------------------
# Snapshots shared by both reads
# --------------------------------------------------------------------------


class _Snapshot:
    """Both lanes' read transactions plus the state digest a cursor binds to."""

    def __init__(self, *, searcher, memory_backend, selection, policy_snapshot, stack: ExitStack,
                 wants_corpus: bool = True, wants_memory: bool = True, wants_links: bool = False) -> None:
        from daecore.storage.index import metadata

        self.policy = policy_snapshot()
        self.degradations: list[str] = []
        # Link reads need the index whatever lanes the population reads: the
        # status cache and memory's written links live there.
        reads_index = (wants_corpus and selection.workspace_ids) or wants_links
        self.searcher = searcher if (reads_index and searcher is not None) else None
        self.links_readable = self.searcher is not None
        # An unreadable corpus lane only degrades a population that reads it.
        # A request whose workspace does not resolve has no corpus lane at all,
        # which is a lane left unread rather than a lane holding nothing.
        if wants_corpus and not selection.workspace_ids:
            self.degradations.append('corpus_workspace_unresolved')
        elif searcher is None and selection.workspace_ids and wants_corpus:
            self.degradations.append('corpus_index_unavailable')
        index_state = None
        if self.searcher is not None:
            index_revision = stack.enter_context(self.searcher.read_snapshot(
                workspace_ids=selection.workspace_ids or None, include_memory=False, include_vectors=False,
            ))
            index_state = [self.searcher.resolved_db_path, metadata.get_meta(self.searcher.conn, 'rebuild_nonce'),
                           index_revision]
        present = wants_memory and memory_backend is not None and memory_backend.store_path.exists()
        self.reader = stack.enter_context(memory_backend.query_snapshot()) if present else None
        if not present and wants_memory:
            self.degradations.append('memory_store_unavailable')
        # Facets, citation counts and attribution can change without changing
        # relevance eligibility. Metadata pages bind the full record revision.
        self.memory_revision = self.reader.record_revision() if self.reader else None
        self.state = digest([index_state, self.memory_revision, access_binding(self.policy)])
        # The served search revision names the generation read; the index's
        # location is host state and stays out of every packet.
        self.index_revision = index_state[2] if index_state else None
        self._memory_backend = memory_backend if wants_memory else None
        self._policy_snapshot = policy_snapshot
        self._present = present

    def link_scopes(self, selection) -> tuple[str, ...]:
        """The scopes whose documents this reader may see: its workspaces and
        the import sources its consent admits."""
        from daecore.memory.policy import consented_source_ids

        return (*selection.workspace_ids, *consented_source_ids(self.policy['consent']))

    def link_read(self, filters: Filters, selection):
        """The paired connection and visible scopes for a links predicate."""
        if filters.links is None:
            return None
        if not self.links_readable:
            raise BrowseError(
                'links_unavailable', 'the source index could not be opened, and the links filter reads it; '
                'retry when it is ready',
            )
        self.reader.attach_query_snapshot(self.searcher.conn, include_metadata=True)
        return self.searcher.conn, self.link_scopes(selection), self.link_roots()

    def link_roots(self) -> dict[str, str]:
        return {entry['workspace_id']: entry['root_path'] for entry in self.policy['registry']['workspaces']
                if entry.get('root_path')}

    def recheck(self) -> None:
        if access_binding(self._policy_snapshot()) != access_binding(self.policy) or (
            (self._memory_backend is not None and self._memory_backend.store_path.exists()) != self._present
        ):
            raise BrowseError('cursor_stale', 'metadata or access changed; restart without a cursor')


def _now_text() -> str:
    """The read instant as the same fixed-precision key stored times compare through."""
    from daecore.memory.records.schema import format_time, utc_now

    return sortable_time(format_time(utc_now()))


# --------------------------------------------------------------------------
# browse
# --------------------------------------------------------------------------


def browse_page(filters: Filters, *, searcher, memory_backend, selection, policy_snapshot,
                order: str = 'recorded_desc', cursor: str | None = None) -> dict[str, Any]:
    """One exact page of the eligible population in recorded-time order."""
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolUnavailable

    if order not in ORDERS:
        raise BrowseError('invalid_request', 'order must be recorded_desc or recorded_asc')
    request = digest([filters.public, list(filters.id_prefixes), filters.state, order, selection.workspace_ids])
    try:
        page = decode_cursor(cursor, kind="browse", frozen_time=True)
    except PageError as exc:
        raise BrowseError(exc.code, str(exc)) from exc
    if page and page['request'] != request:
        raise BrowseError('invalid_cursor', 'the cursor belongs to different filters, order or workspaces')
    try:
        with ExitStack() as stack:
            snapshot = _Snapshot(searcher=searcher, memory_backend=memory_backend, selection=selection,
                                 policy_snapshot=policy_snapshot, stack=stack, wants_corpus=filters.wants_corpus,
                                 wants_memory=filters.wants_memory, wants_links=filters.links is not None)
            if page and page['state'] != snapshot.state:
                raise BrowseError('cursor_stale', 'metadata or access changed; restart without a cursor')
            after = tuple(page['after']) if page else None
            # Continue at the instant the first page was read, so a deadline
            # that passes between pages cannot move records into or out of
            # the population the caller is walking.
            now_text = page['now'] if page else _now_text()
            positions: list[dict[str, Any]] = []
            if snapshot.reader is not None and filters.wants_memory:
                from daecore.memory.canonical.record_holds import decode_record

                rows = _memory_rows(snapshot.reader, filters, consent=snapshot.policy['consent'],
                                    now_text=now_text, order=order, after=after, limit=PAGE_SIZE + 1,
                                    include_payload=True,
                                    link_read=snapshot.link_read(filters, selection)).fetchall()
                ids = [str(row['id']) for row in rows]
                creators = read_creators(snapshot.reader, ids)
                pending = _pending_classifications(snapshot.reader, ids)
                for row in rows:
                    # Eligibility is the SQL predicate the rows came through; the
                    # decode here only serves the excerpt.
                    record, failure = decode_record(str(row['id']), row['payload'])
                    if failure is not None:
                        if 'memory_record_unreadable' not in snapshot.degradations:
                            snapshot.degradations.append('memory_record_unreadable')
                    if record is None:
                        positions.append({'_key': (str(row['recorded_key']), str(row['id'])), '_omitted': True})
                        continue
                    positions.append({'_key': (str(row['recorded_key']), str(row['id'])),
                                      **_memory_item(row, creators, record, pending=pending,
                                                     now_text=now_text)})
            if snapshot.searcher is not None and filters.wants_corpus:
                for row in _corpus_rows(snapshot.searcher, selection, filters, order=order, after=after,
                                        limit=PAGE_SIZE + 1):
                    positions.append({'_key': (str(row['recorded_key']), str(row['id'])), **_corpus_item(row)})
            snapshot.recheck()
        positions.sort(key=lambda item: item['_key'], reverse=order == 'recorded_desc')
        shown = positions[:PAGE_SIZE]
        continuation = (encode_cursor(request, snapshot.state, shown[-1]['_key'], kind="browse", now=now_text)
                        if len(positions) > PAGE_SIZE else None)
        items = [{key: value for key, value in item.items() if not key.startswith('_')}
                 for item in shown if not item.get('_omitted')]
        return {
            'items': items, 'cursor': continuation, 'order': order,
            'population': {'state': filters.state, 'id_prefix': list(filters.lanes),
                           'workspaces': list(selection.workspace_ids), 'filters': dict(filters.public)},
            'degradations': snapshot.degradations,
        }
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise BrowseError('cursor_stale', 'metadata changed during the read; restart without a cursor') from exc
    except ReadPoolUnavailable as exc:
        raise BrowseError('retrieval_busy', str(exc)) from exc


# --------------------------------------------------------------------------
# fetch_stats
# --------------------------------------------------------------------------


def _record_facts(reader, filters: Filters, *, consent: dict, now_text: str, budget_deadline: float,
                  link_read=None):
    """Compact per-record facts for the memory population, or an incomplete marker.

    ``facets`` holds the stored labels; ``strict_facets`` the contract cut
    over the stored posteriors, None for a record the current classifier
    did not score.
    """
    from daecore.memory.records.schema import has_complete_facet_stamp, revision_is_current
    from daecore.retrieval.presentation import strong_facets

    facts: list[dict[str, Any]] = []
    # One row past the cap is what proves the population exceeds it, so the
    # query stops there instead of materializing a whole further batch.
    complete = True
    reason = None
    with closing(_memory_rows(reader, filters, consent=consent, now_text=now_text, order='recorded_asc',
                              after=None, limit=STATS_RECORD_CAP + 1, link_read=link_read)) as cursor:
        # Every row is already eligible: the SQL predicate is the consent rule
        # recall applies, so no record is decoded to count it.
        while True:
            batch = cursor.fetchmany(500)
            if not batch:
                break
            for row in batch:
                record_id = str(row['id'])
                owned = str(row['origin']) == 'authored'
                current = revision_is_current(invalid_at=row['invalid_at'], superseded_by=row['superseded_by'],
                                              pending_winner_for=row['pending_winner_for'])
                lifecycle, tier = _lifecycle_and_tier(row, owned=owned, now_text=now_text)
                facets = json.loads(row['content_types']) if row['content_types'] else []
                posteriors = json.loads(row['facet_posteriors']) if row['facet_posteriors'] else None
                facts.append({
                    'id': record_id, 'type': 'owned' if owned else 'imported', 'current': current,
                    'facets': facets,
                    'strict_facets': strong_facets({
                        'facet_posteriors': posteriors, 'classifier_version': row['classifier_version'],
                        'tau_version': row['tau_version'],
                    }),
                    'lifecycle': lifecycle, 'tier': tier, 'source_provider': row['source_provider'],
                    'workspace_id': row['workspace_id'],
                    # The same predicate browse items and inspect derive from.
                    'stamped': has_complete_facet_stamp(
                        facets, posteriors, row['classifier_version'], row['tau_version'],
                    ),
                    'cited': int(row['citation_count'] or 0) > 0,
                })
            if len(facts) > STATS_RECORD_CAP:
                complete, reason = False, f'the population exceeds {STATS_RECORD_CAP} records'
                break
            if time.monotonic() >= budget_deadline:
                complete, reason = False, 'the aggregate exceeded its time budget'
                break
    return facts, complete, reason


def _contributions(reader, record_ids: set[str], *, budget_deadline: float, include_contributors: bool):
    """Every retained contribution event of the population, correlated per event.

    Events are read by record id in chunks, so the work is bounded by the
    population rather than the whole store, and the time budget is checked
    between chunks. Returns ``(contributions, complete, reason)``.
    """
    conn = reader._connection()
    event_types = tuple(_EVENT_TYPE_ACTION) if include_contributors else ('created',)
    type_marks = ','.join('?' for _ in event_types)
    ordered = sorted(record_ids)
    out: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, len(ordered), 500):
        if time.monotonic() >= budget_deadline:
            return out, False, 'the aggregate exceeded its time budget'
        chunk = ordered[start:start + 500]
        with closing(conn.execute(
            "SELECT record_id, event_type, json_extract(payload, '$.metadata.client') AS client, "
            "json_extract(payload, '$.metadata.model') AS model FROM events "
            'WHERE record_id IN (' + ','.join('?' for _ in chunk) + ') '
            'AND event_type IN (' + type_marks + ') '
            'GROUP BY record_id, event_type, client, model ORDER BY MIN(rowid)',
            (*chunk, *event_types),
        )) as rows:
            for row in rows:
                if time.monotonic() >= budget_deadline:
                    return out, False, 'the aggregate exceeded its time budget'
                out.setdefault(str(row['record_id']), []).append({
                    'action': _EVENT_TYPE_ACTION[str(row['event_type'])],
                    'client': row['client'], 'model': row['model'],
                    'creator': str(row['event_type']) == 'created',
                })
    return out, True, None


def _corpus_facts(searcher, selection, filters: Filters, dimensions: tuple[str, ...]) -> dict[str, Any]:
    conn = searcher.conn
    clauses, params = _corpus_predicate(filters, selection)
    where = ' AND '.join(clauses)
    total = int(conn.execute(f'SELECT COUNT(*) FROM search_occurrences c WHERE {where}', tuple(params)).fetchone()[0])
    by_facet = {
        str(row[0]): int(row[1]) for row in conn.execute(
            f'SELECT ct.value, COUNT(DISTINCT c.id) FROM search_occurrences c, json_each(c.content_types) ct '
            f'WHERE {where} GROUP BY ct.value', tuple(params),
        )
    }
    # The strict cut of the same occurrences in one pass: one count per
    # label, and the occurrences the current classifier never scored
    # under a null label.
    from daecore.inference.roles.classifier import CLASSIFIER_BUNDLE

    labels = (*CLASSIFIER_BUNDLE.contract_tau, 'observation')
    counters: list[str] = []
    counter_params: list[Any] = []
    for facet in labels:
        strong, strong_params = _corpus_facet_sql(facet)
        counters.append(f'SUM(CASE WHEN {strong} THEN 1 ELSE 0 END)')
        counter_params.extend(strong_params)
    scored, scored_params = _corpus_chunk_sql(_scored_sql)
    counters.append(f'SUM(CASE WHEN {scored} THEN 1 ELSE 0 END)')
    counter_params.extend(scored_params)
    counts = conn.execute(
        f'SELECT {", ".join(counters)} FROM search_occurrences c WHERE {where}', (*counter_params, *params),
    ).fetchone()
    by_strict_facet: dict[str | None, int] = {
        facet: int(counts[index] or 0) for index, facet in enumerate(labels) if int(counts[index] or 0)
    }
    unscored = total - int(counts[len(labels)] or 0)
    if unscored:
        by_strict_facet[None] = unscored
    return {'total': total, 'by_facet': by_facet, 'by_strict_facet': by_strict_facet,
            'groups': _corpus_group_counts(conn, where, params, dimensions) if dimensions else []}


def _link_report(snapshot, conn, filters: Filters, selection, facts: list[dict[str, Any]], *,
                 deadline: float) -> dict[str, Any]:
    """Citations by status and written links by what they resolve to, over
    the population, reading the index through ``conn``; raises
    LinkCountDeadline past ``deadline``."""
    from daecore.memory.policy import consented_source_ids
    from daecore.server.reads.browse_links import citation_counts, written_link_counts

    current = [fact['id'] for fact in facts if fact['current']]
    consent = snapshot.policy['consent']
    files: list[tuple[str, str]] = []
    if snapshot.searcher is not None and filters.wants_corpus and selection.workspace_ids:
        clauses, params = _corpus_predicate(filters, selection)
        files = [(str(row[0]), str(row[1])) for row in conn.execute(
            'SELECT DISTINCT ch.workspace_id, ch.source_path FROM search_occurrences c '
            f'JOIN chunks ch ON ch.id = c.id WHERE {" AND ".join(clauses)}',
            tuple(params),
        )]
    return {
        'citations': citation_counts(
            snapshot.reader._connection() if snapshot.reader is not None else None, conn,
            current if snapshot.reader is not None else [], scopes=snapshot.link_scopes(selection),
            consent=consent, deadline=deadline,
            roots=snapshot.link_roots(),
        ),
        'written': written_link_counts(
            conn, memory_ids=current,
            files=files, selected=selection.workspace_ids, imports=consented_source_ids(consent),
            roots=snapshot.link_roots(),
            deadline=deadline,
        ),
        'unit': ('citations the current memories of the population make in their bodies and notes, by status '
                 'as the index last judged them for this reader (pending: not judged yet; moved: judged where '
                 'the cited file probably moved); written links in owned bodies, active local notes and the files holding '
                 'its source passages, by what each resolves to here'),
    }


def _link_counts(searcher, snapshot, filters: Filters, selection, facts: list[dict[str, Any]], *,
                 deadline: float) -> tuple[dict[str, Any] | None, str | None]:
    """The links block and None, or None and the notice naming why it is
    missing: the index could not be read, or counting ran out of time. They
    are an addition: every other count stands either way."""
    import logging

    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.server.reads.browse_links import LinkCountDeadline
    from daecore.storage.database import DB_ERRORS, ReadPoolUnavailable

    if searcher is None:
        return None, 'links_unavailable'
    try:
        # Nested inside a corpus read, this is that read's own snapshot.
        with searcher.read_snapshot(workspace_ids=selection.workspace_ids or None, include_memory=False,
                                    include_vectors=False):
            conn = searcher.conn
            store = snapshot.reader._connection() if snapshot.reader is not None else None
            if snapshot.reader is not None and not any(
                row[1] == 'canonical_memory' for row in conn.execute('PRAGMA database_list')
            ):
                snapshot.reader.attach_query_snapshot(conn, include_metadata=True)
            with _sql_budget((store, conn), deadline):
                report = _link_report(snapshot, conn, filters, selection, facts, deadline=deadline)
    except (LinkCountDeadline, _StatsBudgetExceeded):
        return None, 'links_incomplete'
    except (MemoryQueryChanged, ReadPoolUnavailable, RetrievalStateChanged, OSError, *DB_ERRORS):
        logging.getLogger(__name__).warning('link counts could not be read', exc_info=True)
        return None, 'links_unavailable'
    return report, None


def _facet_report(facts: list[dict[str, Any]], corpus: dict[str, Any] | None) -> dict[str, Any]:
    """Both facet cuts of the whole population, side by side.

    ``loose`` counts the stored recall-leaning labels; ``strict`` counts the
    contract cut over the stored posteriors, with records lacking usable scores
    from the current classifier reported as ``unscored`` rather than guessed.
    """
    loose: dict[str, int] = {}
    strict: dict[str, int] = {}
    unscored = 0
    for fact in facts:
        for label in dict.fromkeys(fact['facets']):
            loose[label] = loose.get(label, 0) + 1
        if fact['strict_facets'] is None:
            unscored += 1
        else:
            for label in fact['strict_facets']:
                strict[label] = strict.get(label, 0) + 1
    if corpus:
        for label, count in corpus['by_facet'].items():
            loose[label] = loose.get(label, 0) + count
        for label, count in corpus['by_strict_facet'].items():
            if label is None:
                unscored += count
            else:
                strict[label] = strict.get(label, 0) + count
    return {
        'loose': dict(sorted(loose.items())), 'strict': dict(sorted(strict.items())), 'unscored': unscored,
        'unit': 'records carrying the label under each cut; a record can carry several',
    }


def _bucket_keys(dimension: str, fact: dict[str, Any], contributions: list[dict[str, Any]]) -> list[Any]:
    """The values one record contributes to a dimension; several for overlapping ones."""
    if dimension == 'record_type':
        return [fact['type']]
    if dimension == 'source_provider':
        return [fact['source_provider'] if fact['type'] != 'owned' else _INAPPLICABLE]
    if dimension == 'facet':
        return list(dict.fromkeys(fact['facets'])) or [_INAPPLICABLE]
    if dimension == 'strict_facet':
        # A record the current classifier never scored is an explicit null
        # bucket, like unknown attribution.
        return [None] if fact['strict_facets'] is None else list(fact['strict_facets'])
    if dimension == 'lifecycle':
        return [fact['lifecycle']]
    if dimension == 'tier':
        return [fact['tier']]
    if dimension == 'origin_workspace':
        return [fact['workspace_id']]
    if dimension in ('creator_client', 'creator_model'):
        creators = [item for item in contributions if item['creator']]
        if not creators:
            return [None]
        return [creators[0]['client' if dimension == 'creator_client' else 'model']]
    raise ValueError(dimension)


def _spelled_models(contributions: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """Contributions with each model shown in its key's most frequent spelling.

    Spellings that differ only in case or separators group as one model; the
    group shows the spelling the population used most (the first in sorted
    order on a tie). Stored values are untouched.
    """
    spellings: dict[str, Counter] = {}
    for items in contributions.values():
        for item in items:
            if isinstance(item.get('model'), str):
                spellings.setdefault(model_key(item['model']), Counter())[item['model']] += 1
    shown = {key: min(counts.items(), key=lambda pair: (-pair[1], pair[0]))[0] for key, counts in spellings.items()}
    return {record_id: [{**item, 'model': shown[model_key(item['model'])]} if isinstance(item.get('model'), str)
                        else item for item in items]
            for record_id, items in contributions.items()}


def _group(facts: list[dict[str, Any]], contributions: dict[str, list[dict[str, Any]]],
           dimensions: tuple[str, ...], corpus: dict[str, Any] | None) -> dict[str, Any]:
    if {'creator_model', 'contributor_model'} & set(dimensions):
        contributions = _spelled_models(contributions)
    contributor_dims = [dimension for dimension in dimensions if dimension in _CONTRIBUTOR_DIMENSIONS]
    plain_dims = [dimension for dimension in dimensions if dimension not in _CONTRIBUTOR_DIMENSIONS]
    buckets: dict[tuple, set[str]] = {}
    for fact in facts:
        items = contributions.get(fact['id'], [])
        plain_values = [_bucket_keys(dimension, fact, items) for dimension in plain_dims]
        if contributor_dims:
            contributor_values = {
                tuple(item[dimension[len('contributor_'):]] for dimension in contributor_dims) for item in items
            } or {tuple(None for _ in contributor_dims)}
        else:
            contributor_values = {()}
        for contributor_value in sorted(contributor_values, key=str):
            _combine(buckets, plain_values, contributor_value, plain_dims, contributor_dims, dimensions, fact['id'])
    overlapping = bool(contributor_dims) or 'facet' in dimensions or 'strict_facet' in dimensions
    merged: dict[str, dict[str, Any]] = {}
    for bucket in [
        {'key': dict(zip(dimensions, key, strict=True)), 'records': len(ids)}
        for key, ids in buckets.items()
    ] + (corpus['groups'] if corpus is not None else []):
        # Both lanes can carry one key; one bucket per key counts them together.
        slot = merged.setdefault(json.dumps(bucket['key'], sort_keys=True, default=str), {**bucket, 'records': 0})
        slot['records'] += bucket['records']
        _check_group_count(merged)
    rendered = list(merged.values())
    rendered.sort(key=lambda bucket: (-bucket['records'], json.dumps(bucket['key'], sort_keys=True, default=str)))
    return {'dimensions': list(dimensions), 'buckets': rendered, 'overlapping': overlapping}


def _check_group_count(buckets) -> None:
    if len(buckets) > STATS_GROUPS_MAX:
        raise BrowseError('group_cardinality', f'the population exceeds {STATS_GROUPS_MAX} groups; narrow the filters')


def _combine(buckets, plain_values, contributor_value, plain_dims, contributor_dims, dimensions, record_id):
    """Cross the plain dimension values (each possibly several) with one contributor tuple."""
    def expand(index: int, chosen: dict[str, Any]) -> None:
        if index == len(plain_dims):
            key = tuple(
                chosen[dimension] if dimension in chosen
                else contributor_value[contributor_dims.index(dimension)]
                for dimension in dimensions
            )
            buckets.setdefault(key, set()).add(record_id)
            _check_group_count(buckets)
            return
        for value in plain_values[index]:
            expand(index + 1, {**chosen, plain_dims[index]: value})

    expand(0, {})


def _corpus_group_counts(conn, where: str, params: list, dimensions: tuple[str, ...]) -> list[dict[str, Any]]:
    """Count requested joint values on occurrences, under the existing SQL budget.

    Multi-label dimensions expand per occurrence before aggregation. Distinct
    identities prevent repeated stored labels from inflating a bucket; no
    product of marginal counts can reconstruct this correlation.
    """
    expressions = {'record_type': "'corpus'", 'source_provider': 'c.source',
                   'origin_workspace': 'c.workspace_id'}
    joins, join_params = [], []
    if 'facet' in dimensions:
        joins.append('LEFT JOIN json_each(c.content_types) loose ON 1')
        expressions['facet'] = 'loose.value'
    if 'strict_facet' in dimensions:
        joins.append('JOIN chunks ch ON ch.id=c.id')
        labels = []
        for facet in FACETS:
            strong, strong_params = _strong_facet_sql(
                facet, version_expr='ch.classifier_version', tau_expr='ch.tau_version',
                posterior_expr=lambda role: f"json_extract(ch.facet_posteriors, '$.{role}')",
                posterior_type_expr=lambda role: f"json_type(ch.facet_posteriors, '$.{role}')",
            )
            labels.append(f"CASE WHEN {strong} THEN '{facet}' END")
            join_params.extend(strong_params)
        joins.append(f"LEFT JOIN json_each(json_array({', '.join(labels)})) strong ON strong.value IS NOT NULL")
        expressions['strict_facet'] = 'strong.value'
    selected = [expressions.get(dimension, "'inapplicable'") for dimension in dimensions]
    columns = ', '.join(str(index + 1) for index in range(len(dimensions)))
    rows = conn.execute(
        f"SELECT {', '.join(selected)}, COUNT(DISTINCT c.id) FROM search_occurrences c "
        f"{' '.join(joins)} WHERE {where} GROUP BY {columns} LIMIT ?",
        (*join_params, *params, STATS_GROUPS_MAX + 1),
    ).fetchall()
    _check_group_count(rows)
    return [{'key': dict(zip(dimensions, tuple(row)[:-1], strict=True)), 'records': int(row[-1])}
            for row in rows]


class _StatsBudgetExceeded(Exception):
    """SQLite stopped this aggregate at its deadline."""


@contextmanager
def _sql_budget(leased, deadline: float):
    """Bound SQL work on the ``leased`` connections (None skipped) until
    ``deadline``; never retain a handler."""
    from daecore.storage.database import DB_OPERATIONAL_ERRORS

    expired = False
    connections = []

    def stop() -> bool:
        nonlocal expired
        expired = time.monotonic() >= deadline
        return expired

    try:
        for conn in leased:
            if conn is not None:
                conn.set_progress_handler(stop, STATS_PROGRESS_OPS)
                connections.append(conn)
        yield
    except DB_OPERATIONAL_ERRORS as exc:
        if expired:
            raise _StatsBudgetExceeded from exc
        raise
    finally:
        for conn in connections:
            conn.set_progress_handler(None, 0)


def fetch_stats(filters: Filters, *, searcher, memory_backend, selection, policy_snapshot,
                group_by: tuple[str, ...] = ()) -> dict[str, Any]:
    """Exact counts over the eligible population, plus optional breakdowns."""
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolUnavailable

    started = time.monotonic()
    try:
        with ExitStack() as stack:
            snapshot = _Snapshot(searcher=searcher, memory_backend=memory_backend, selection=selection,
                                 policy_snapshot=policy_snapshot, stack=stack, wants_corpus=filters.wants_corpus,
                                 wants_memory=filters.wants_memory, wants_links=filters.links is not None)
            facts: list[dict[str, Any]] = []
            complete, reason = True, None
            # A lane the population needs that cannot be opened is not a
            # lane with zero records: the count is incomplete and says why.
            if 'memory_store_unavailable' in snapshot.degradations:
                complete, reason = False, 'the memory store could not be opened'
            elif 'corpus_index_unavailable' in snapshot.degradations:
                complete, reason = False, (
                    'the source index could not be opened; count memory alone with id_prefix mem_ and imp_'
                )
            elif 'corpus_workspace_unresolved' in snapshot.degradations:
                complete, reason = False, (
                    'this directory resolves to no workspace, so no source passages were counted; '
                    'name a workspace, or count memory alone with id_prefix mem_ and imp_'
                )
            contributions: dict[str, list[dict[str, Any]]] = {}
            corpus = None
            deadline = started + STATS_TIME_BUDGET_SECONDS
            try:
                with _sql_budget((snapshot.reader._connection() if snapshot.reader else None,
                                  snapshot.searcher.conn if snapshot.searcher else None), deadline):
                    if complete and snapshot.reader is not None and filters.wants_memory:
                        facts, complete, reason = _record_facts(
                            snapshot.reader, filters, consent=snapshot.policy['consent'], now_text=_now_text(),
                            budget_deadline=started + STATS_TIME_BUDGET_SECONDS,
                            link_read=snapshot.link_read(filters, selection),
                        )
                    if snapshot.reader is not None and facts and complete:
                        contributions, complete, reason = _contributions(
                            snapshot.reader, {fact['id'] for fact in facts},
                            budget_deadline=started + STATS_TIME_BUDGET_SECONDS,
                            include_contributors=bool(set(group_by) & _CONTRIBUTOR_DIMENSIONS),
                        )
                    if complete and snapshot.searcher is not None and filters.wants_corpus:
                        corpus = _corpus_facts(snapshot.searcher, selection, filters, group_by)
            except _StatsBudgetExceeded:
                complete, reason = False, 'the aggregate exceeded its time budget'
            spent = time.monotonic() - started
            # Link counts read the index whatever lanes the population reads,
            # in the time the counts above left.
            links = None
            if complete:
                links, missing = _link_counts(searcher, snapshot, filters, selection, facts, deadline=deadline)
                if missing is not None:
                    snapshot.degradations.append(missing)
            snapshot.recheck()
        result: dict[str, Any] = {
            'population': {'state': filters.state, 'id_prefix': list(filters.lanes),
                           'workspaces': list(selection.workspace_ids), 'filters': dict(filters.public)},
            'unit': 'records',
            'snapshot': {'memory_revision': snapshot.memory_revision, 'index_revision': snapshot.index_revision},
            'complete': complete,
            'degradations': snapshot.degradations,
        }
        if not complete:
            # A partial count would be an estimate in disguise: an aggregate
            # that stopped early reports why, and nothing it did not finish.
            result['reason'] = reason
            return result
        aggregated = time.monotonic()
        owned = [fact for fact in facts if fact['type'] == 'owned']
        imported = [fact for fact in facts if fact['type'] == 'imported']
        creators = {fact['id']: next((item for item in contributions.get(fact['id'], []) if item['creator']), None)
                    for fact in facts}
        known_model = sum(1 for fact in facts if creators[fact['id']] and creators[fact['id']]['model'] is not None)
        known_client = sum(1 for fact in facts if creators[fact['id']] and creators[fact['id']]['client'] is not None)
        corpus_total = corpus['total'] if corpus else 0
        owned_current = [fact for fact in owned if fact['current']]
        measures = {
            'totals': {'records': len(facts) + corpus_total, 'owned': len(owned), 'imported': len(imported),
                       'corpus': corpus_total},
            'attribution': {
                'creator_model': {'known': known_model, 'unknown': len(facts) - known_model, 'inapplicable': corpus_total},
                'creator_client': {'known': known_client, 'unknown': len(facts) - known_client, 'inapplicable': corpus_total},
                'note': ('the generic host-agent producer fallback counts as unknown client unless a retained '
                         'event names the actual client'),
            },
            # Both coverage blocks name their own denominator: this one counts
            # every owned revision the population holds, retired ones included,
            # while citations count only current bodies.
            'classification': {'complete': sum(1 for fact in owned if fact['stamped']),
                               'incomplete': sum(1 for fact in owned if not fact['stamped']),
                               'population': len(owned),
                               'unit': 'owned records of any state carrying a complete stamp from any classifier'},
            'citations': {'cited': sum(1 for fact in owned_current if fact['cited']), 'population': len(owned_current),
                          'unit': 'owned current records with at least one citation'},
            'facets': _facet_report(facts, corpus),
        }
        if links is not None:
            measures['links'] = links
        if group_by:
            measures['groups'] = _group(facts, contributions, group_by, corpus)
        # The counts above answer to the budget; the link counts spent only what it left.
        if spent + (time.monotonic() - aggregated) >= STATS_TIME_BUDGET_SECONDS:
            result.update(complete=False, reason='the aggregate exceeded its time budget')
        else:
            result.update(measures)
        return result
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise BrowseError('snapshot_changed', 'metadata changed during the aggregate; retry') from exc
    except ReadPoolUnavailable as exc:
        raise BrowseError('retrieval_busy', str(exc)) from exc


__all__ = [
    'ACTIONS',
    'FACETS',
    'GROUP_DIMENSIONS',
    'GROUP_DIMENSIONS_MAX',
    'ID_PREFIXES',
    'LIFECYCLES',
    'ORDERS',
    'PAGE_SIZE',
    'STATES',
    'BrowseError',
    'Filters',
    'browse_page',
    'read_creators',
    'compile_filters',
    'compile_group_by',
    'fetch_stats',
]
