"""Resolve an exact owned-memory erasure set without opening a writable store."""
from __future__ import annotations

import json
import time
from contextlib import closing, nullcontext
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from daecore.classifier.labels import LABEL_FILTER_KEYS
from daecore.memory.canonical.correction_reads import contribution_metadata_sql
from daecore.memory.canonical.erasure_ledger import ErasureTarget
from daecore.memory.canonical.query_projection import succession_join_sql
from daecore.memory.filter_request import resolve_origin_workspace
from daecore.memory.filter_sql import (
    EVENT_ACTIONS,
    EVENT_TYPE_ACTION,
    NOTE_ACTION,
    memory_filter_sql,
    retained_origin_exists,
)
from daecore.memory.filtering import FIELDS
from daecore.memory.records.schema import workspace_origins
from daecore.read_vocabulary import INAPPLICABLE
from daecore.time_utils import sortable_time


class ForgetError(RuntimeError):
    """An erasure request cannot be resolved, scheduled or executed safely."""


FILTER_INPUT_MAX_BYTES = 64 * 1024

_READ_FIELDS = frozenset(row.name for row in FIELDS)
# What a deliberate erasure may select by. A field the reads gain later is
# refused here until it is named: erasure is permanent, so its selection
# never widens by accident.
_SELECTORS = frozenset({'id_prefix', 'state', 'created_by', 'contributed_by', 'recorded_from', 'recorded_to',
                        'lifecycle', 'tier', 'origin_workspace', 'contains', 'match'})


@dataclass(frozen=True)
class ForgetPlan:
    scope: dict[str, Any]
    record_ids: tuple[str, ...]
    incarnation_ids: tuple[str, ...]
    confirmation_phrase: str
    direct_match_count: int
    shared_origin_count: int | None
    quarantined_count: int = 0
    unattributable_held_count: int = 0
    exclusion_generation: int = 0
    origin_selection: tuple[str, tuple[str, ...]] | None = None

    def __post_init__(self):
        if type(self.exclusion_generation) is not int or self.exclusion_generation < 0:
            raise ValueError('forget plan exclusion generation is invalid')
        if len(self.record_ids) != len(self.incarnation_ids) or len(set(self.record_ids)) != len(self.record_ids):
            raise ValueError('forget plan identities and incarnations differ or repeat')
        if not 0 < self.direct_match_count <= self.record_count:
            raise ValueError('forget plan direct count must fit its sealed targets')
        if self.shared_origin_count is not None and not 0 <= self.shared_origin_count <= self.record_count:
            raise ValueError('forget plan shared count must fit its sealed targets')
        object.__setattr__(self, 'scope', MappingProxyType(dict(self.scope)))
        # Reject malformed identities at resolution, before anything can be approved.
        for record_id, incarnation_id in zip(self.record_ids, self.incarnation_ids, strict=True):
            ErasureTarget(record_id, incarnation_id)

    @property
    def record_count(self):
        return len(self.record_ids)

    @property
    def historical_count(self):
        return self.record_count - self.direct_match_count

    @property
    def targets(self):
        return tuple(ErasureTarget(record_id, incarnation_id) for record_id, incarnation_id
                     in zip(self.record_ids, self.incarnation_ids, strict=True))


def required_confirmation_phrase(record_count: int, *, all_records: bool = False) -> str:
    noun = 'memory' if record_count == 1 else 'memories'
    if all_records:
        return f'I understand Daecore will permanently erase ALL {record_count} of my memories and cannot restore them'
    return f'I understand Daecore will permanently erase {record_count} {noun} and cannot restore them'


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON field')
        result[key] = value
    return result


def decode_filter(text: str) -> dict:
    """Read a filter object without accepting duplicate JSON keys as a choice."""
    if len(text.encode('utf-8')) > FILTER_INPUT_MAX_BYTES:
        raise ForgetError('filter JSON must fit within 64 KiB')
    try:
        value = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ForgetError('filter must be valid JSON with no duplicate fields') from exc
    if not isinstance(value, dict) or not value:
        raise ForgetError('filter must be a non-empty JSON object; use --all for all retained memory')
    reject_classifier_selectors(value)
    return value


def reject_classifier_selectors(raw) -> None:
    """Classifier descriptions never decide permanent erasure membership."""
    if isinstance(raw, dict) and (selectors := set(raw) & LABEL_FILTER_KEYS):
        # Worded without naming the optional classifier, which nothing reveals unless installed.
        raise ForgetError('forget does not support these selectors: ' + ', '.join(sorted(selectors))
                          + '; find candidates with browse, then forget their exact mem_ references')


def _payload(raw, record_id):
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(value, dict) or value.get('id') != record_id:
        return None
    return value


def _origins(payload):
    if payload is None:
        return None
    primary = payload.get('workspace_id')
    metadata = payload.get('metadata')
    if metadata is None:
        metadata = {}
    if (primary is not None and not isinstance(primary, str)) or not isinstance(metadata, dict):
        return None
    additional = metadata.get('corroboration_origins', [])
    if not isinstance(additional, list) or any(not isinstance(value, str) for value in additional):
        return None
    return workspace_origins(primary, additional)


def _sql_time_known(value):
    # The shared SQL key pads whole seconds; it does not convert offsets or
    # arbitrary precision. Held rows must use a form it can compare faithfully.
    if not isinstance(value, str) or (normalized := sortable_time(value)) is None:
        return False
    return normalized == (value[:19] + '.000000Z' if len(value) == 20 else value)


def _held_membership_known(row, filters):
    """Only fields this filter uses must be trustworthy; other held content stays erasable."""
    from daecore.memory.records.contracts import memory_id

    # Reference columns are constrained by the admitted SQLite schema. The
    # optional retirement time is text, so a malformed value is not proof of
    # retirement and must not quietly exclude a held row from current-state filters.
    # Lifecycle and tier belong to current memories only, so they read it whatever the state filter.
    reads_retirement = filters.state != 'all' or filters.lifecycle or filters.tier
    if reads_retirement and row['invalid_at'] is not None and not _sql_time_known(row['invalid_at']):
        return False
    if filters.recorded is not None and not _sql_time_known(row['created_at']):
        return False
    if filters.lifecycle and not _sql_time_known(row['dormant_at']):
        return False
    if filters.tier and (row['tier_mode'] != 'auto' or
                         (row['auto_long_until'] is not None and not _sql_time_known(row['auto_long_until']))):
        return False
    payload = _payload(row['payload'], row['id'])
    if filters.origin_workspace is not None and _origins(payload) is None:
        return False
    contributed = filters.contributed_by
    if contributed is not None and contributed.get('action') in (None, NOTE_ACTION) and not _notes_known(
            payload, contributed):
        return False
    if filters.query is not None:
        return (payload is not None and isinstance(row['content'], str)
                and payload.get('content') == row['content'] and memory_id(row['content']) == row['id'])
    return True


def _notes_known(payload, predicate) -> bool:
    """Whether a held row's notes carry the fields a contribution predicate reads, as the event scan checks events."""
    from daecore.memory.records.contracts import ANNOTATIONS_KEY

    if payload is None or not isinstance(metadata := payload.get('metadata') or {}, dict):
        return False
    notes = metadata.get(ANNOTATIONS_KEY, [])
    if not isinstance(notes, list) or any(not isinstance(note, dict) for note in notes):
        return False
    fields = predicate.keys() & {'client', 'model'}
    dated = 'from' in predicate or 'to' in predicate
    return all(
        all(note.get(key) is None or (isinstance(note[key], str) and note[key].strip()) for key in fields)
        and (not dated or _sql_time_known(note.get('at')))
        for note in notes
    )


def _projects(connection):
    from daecore.memory.canonical.project_links import project_view
    from daecore.workspace.registry import load_registry

    return project_view(connection, load_registry())


def resolve_forget_workspace(connection, token, *, projects=None):
    return resolve_origin_workspace(projects or _projects(connection), token,
                                    retained_origin=lambda value: retained_origin_exists(connection, value))


def _compile(connection, raw, *, projects=None):
    from daecore.memory.filter_request import compile_filters

    if not isinstance(raw, dict) or not raw:
        raise ForgetError('filter must be a non-empty JSON object; use --all for all retained memory')
    reject_classifier_selectors(raw)
    # Null or blank words filter nothing, so they never stand in for a predicate.
    words = raw.get('contains')
    blank = words is None or (isinstance(words, str) and not words.strip())
    if not set(raw) - {'strict', 'match', 'id_prefix'} - ({'contains'} if blank else set()):
        raise ForgetError('filter needs a memory predicate; use state: all or --all for an unrestricted selection')
    unsupported = {key for key in raw if key in _READ_FIELDS and key not in _SELECTORS}
    if unsupported:
        raise ForgetError('forget does not support these filters: ' + ', '.join(sorted(unsupported)))
    if any(raw.get(key) == INAPPLICABLE for key in ('lifecycle', 'tier')):
        raise ForgetError('forget does not select by an inapplicable lifecycle or tier; name the memories instead')
    if 'id_prefix' in raw and raw['id_prefix'] != ['mem_']:
        raise ForgetError('forget selects owned mem_ memory only; agent memories and file passages are source-owned')
    from daecore.time_utils import calendar

    # Its dates are local days, as an agent's filter dates are.
    return compile_filters({**raw, 'id_prefix': ['mem_']},
                           resolve_workspace=lambda token: resolve_forget_workspace(connection, token, projects=projects)[0],
                           calendar=calendar())


def _direct_matches(connection, filters, *, at, deadline, workspace_scope):
    from daecore.memory.canonical.query_projection import padded_time_sql
    from daecore.memory.records.contracts import memory_id
    from daecore.storage.index.text_match import TextMatcher

    unknown_held, held_ids = set(), set()
    held_rows = connection.execute(
        "SELECT rec.* FROM records rec JOIN record_holds h ON h.record_id=rec.id "
        "WHERE substr(rec.id,1,4)='mem_' ORDER BY rec.id")
    with closing(held_rows):
        for row in held_rows:
            held_ids.add(row['id'])
            if time.monotonic() >= deadline:
                raise ForgetError('erasure selection exceeded its time budget; no complete plan was produced')
            if not _held_membership_known(row, filters):
                unknown_held.add(row['id'])
    unknown_held.update(_unknown_held_attribution(connection, filters, deadline, held_ids))
    if unknown_held and not workspace_scope:
        raise ForgetError(f'filter membership is unknown for {len(unknown_held)} held record(s); '
                          'no complete plan was produced; use an exact reference or --all')
    if filters.tier:
        # A stored tier mode this build cannot interpret belongs to neither
        # tier, so a tier erasure refuses rather than silently skip it.
        unreadable = connection.execute(
            "SELECT count(*) FROM records WHERE substr(id,1,4)='mem_' "
            "AND tier_mode IS NOT NULL AND tier_mode != 'auto'").fetchone()[0]
        if unreadable:
            raise ForgetError(f'tier membership is unknown for {unreadable} record(s) whose stored tier this '
                              'version cannot read; no complete plan was produced; use an exact reference or --all')
    predicate, params = memory_filter_sql(filters, now_text=sortable_time(at.isoformat()))
    if workspace_scope:
        # The old workspace shortcut explicitly discloses held rows with unknown
        # provenance. Prevent their damaged JSON from being parsed even if SQLite
        # rearranges WHERE terms; the ID exclusion below remains authoritative.
        predicate = predicate.replace('rec.payload', "(CASE WHEN json_valid(rec.payload) THEN rec.payload ELSE '{}' END)")
    cte = ("WITH r AS (SELECT id, 'authored' AS origin, invalid_at, superseded_by, pending_winner_for, "
           f"{padded_time_sql('created_at')} AS timeline_at FROM records WHERE substr(id,1,4)='mem_') ")
    projection = 'rec.id, rec.content, rec.payload' if filters.query else 'rec.id'
    query = (cte + f'SELECT {projection} FROM r JOIN records rec ON rec.id=r.id '
             'WHERE rec.id NOT IN (SELECT value FROM json_each(?)) AND ' + predicate +
             ' ORDER BY r.timeline_at, rec.id')
    matches = []
    with (closing(connection.execute(query, (json.dumps(sorted(unknown_held)), *params))) as rows,
          TextMatcher() if filters.query else nullcontext() as matcher):
        while batch := rows.fetchmany(64):
            for row in batch:
                if time.monotonic() >= deadline:
                    raise ForgetError('erasure selection exceeded its time budget; no complete plan was produced')
                if filters.query:
                    payload = _payload(row['payload'], row['id'])
                    body = row['content']
                    if payload is None or payload.get('content') != body or memory_id(body) != row['id']:
                        raise ForgetError('a candidate memory body could not be verified; no complete plan was produced')
                    if not matcher.matches(filters.query, body):
                        continue
                matches.append(str(row['id']))
    return tuple(matches), unknown_held


def _unknown_held_attribution(connection, filters, deadline, held_ids):
    """Check relevant held event fields in one scan, never one query per record."""
    predicates = []
    if filters.created_by is not None:
        predicates.append((filters.created_by, ('created',)))
    if filters.contributed_by is not None and filters.contributed_by.get('action') != NOTE_ACTION:
        # Held notes are checked with their row's payload.
        predicate = filters.contributed_by
        predicates.append((predicate, EVENT_ACTIONS[predicate['action']] if 'action' in predicate else EVENT_TYPE_ACTION))
    unknown = set()
    if not predicates or not held_ids:
        return unknown
    created = set()
    rows = connection.execute(
        f"SELECT e.*, {contribution_metadata_sql(ordinary='NULL')} AS decision_author "
        "FROM events e JOIN record_holds h ON h.record_id=e.record_id "
        "WHERE substr(e.record_id,1,4)='mem_'")
    with closing(rows):
        for row in rows:
            if row['event_type'] == 'created':
                created.add(row['record_id'])
            if time.monotonic() >= deadline:
                raise ForgetError('erasure selection exceeded its time budget; no complete plan was produced')
            for predicate, event_types in predicates:
                if row['event_type'] not in event_types:
                    continue
                if ('from' in predicate or 'to' in predicate) and not _sql_time_known(row['created_at']):
                    unknown.add(row['record_id'])
                fields = predicate.keys() & {'client', 'model'}
                if not fields:
                    continue
                try:
                    if row['event_type'] in ('superseded', 'correction_reverted', 'readopted'):
                        metadata = json.loads(row['decision_author'], object_pairs_hook=_unique_object)
                    else:
                        payload = json.loads(row['payload'], object_pairs_hook=_unique_object)
                        metadata = payload.get('metadata', {}) if isinstance(payload, dict) else None
                except (ValueError, TypeError, RecursionError):
                    metadata = None
                if not isinstance(metadata, dict) or any(
                    metadata.get(key) is not None and
                    (not isinstance(metadata[key], str) or not metadata[key].strip()) for key in fields
                ):
                    unknown.add(row['record_id'])
    if any('created' in event_types for _, event_types in predicates):
        unknown.update(held_ids - created)
    return unknown


def capture_forget_plan(connection, *, reference, workspace, filters, at, deadline):
    from daecore.memory.reference import resolve_erasure_reference

    if filters is not None:
        reject_classifier_selectors(filters)
    projects = _projects(connection)
    excluded = set()
    if reference is not None:
        record_id = resolve_erasure_reference(connection, reference)
        direct = (record_id,)
        scope = {'kind': 'record', 'reference': record_id}
    elif workspace is not None:
        (workspace_id, *_), label = resolve_forget_workspace(connection, workspace, projects=projects)
        compiled = _compile(connection, {'origin_workspace': workspace_id, 'state': 'all'}, projects=projects)
        direct, excluded = _direct_matches(connection, compiled, at=at, deadline=deadline, workspace_scope=True)
        scope = {'kind': 'workspace', 'workspace_id': workspace_id, 'workspace_label': label}
    elif filters is not None:
        compiled = _compile(connection, filters, projects=projects)
        direct, excluded = _direct_matches(connection, compiled, at=at, deadline=deadline, workspace_scope=False)
        # No text predicate or contributor value enters durable request metadata.
        scope = {'kind': 'filter', 'state': compiled.state}
    else:
        direct = tuple(str(row['id']) for row in connection.execute(
            "SELECT id FROM records WHERE substr(id,1,4)='mem_' ORDER BY created_at,id"))
        scope = {'kind': 'all'}
    if not direct:
        raise ForgetError('no owned memory matches the requested scope')
    rows = connection.execute(
        'WITH RECURSIVE selected(id,incarnation_id) AS ('
        'SELECT id,incarnation_id FROM records WHERE id IN (SELECT value FROM json_each(?)) UNION '
        'SELECT r.id,r.incarnation_id FROM records r JOIN record_queries p ON p.id=r.id '
        f'JOIN selected s ON {succession_join_sql("p", "s")} WHERE substr(r.id,1,4)=\'mem_\') '
        'SELECT r.id,r.incarnation_id,r.payload,h.record_id AS held FROM selected s JOIN records r ON r.id=s.id '
        'LEFT JOIN record_holds h ON h.record_id=r.id ORDER BY r.created_at,r.id', (json.dumps(direct),))
    targets = {}
    shared, known, held = 0, True, 0
    with closing(rows):
        while batch := rows.fetchmany(64):
            for row in batch:
                if time.monotonic() >= deadline:
                    raise ForgetError('erasure selection exceeded its time budget; no complete plan was produced')
                targets[str(row['id'])] = str(row['incarnation_id'])
                held += row['held'] is not None
                origins = _origins(_payload(row['payload'], row['id']))
                if origins is None:
                    known = False
                elif len({projects.scope(origin) for origin in origins if origin is not None}) > 1:
                    shared += 1
    if not set(direct) <= targets.keys():
        raise ForgetError('no owned memory matches the requested reference')
    ordered = tuple(dict.fromkeys((*direct, *targets)))
    token = workspace or (filters or {}).get('origin_workspace')
    selection = (token, resolve_forget_workspace(connection, token, projects=projects)[0]) if token else None
    return ForgetPlan(scope, ordered, tuple(targets[rid] for rid in ordered),
                      required_confirmation_phrase(len(ordered), all_records=scope['kind'] == 'all'),
                      len(direct), shared if known else None, int(held), len(excluded - targets.keys()),
                      origin_selection=selection)
