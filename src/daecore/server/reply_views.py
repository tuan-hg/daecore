"""Pure MCP detail views; shared read payloads and saved outcomes stay intact.

``more`` measures the rendered section: list entries, text characters, or
object fields. Events and delivered queries count the rows the section would
carry, not its envelope or total history. Browse's ``record_facts`` is a list of rows keyed by item id,
in item order; its count is the number of nonempty fact rows, including neither
bare ids nor the number of individual facts. Its ``full_text`` holds one whole
body per item, in item order, and replaces the previews. Hidden pages expose no cursor.

Body availability is the one lazy section: the producer's already-bounded
predecessor list plus its successor supplies the count without reading bodies.
An unchanged chain head proves a non-self successor no longer resolves. When
expanded bodies are present, their actual size is the authority.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, TypedDict

from daecore.memory.records.contracts import EVENT_HEADER_TIME_PATHS, forgotten_count
from daecore.retrieval.presentation import evidence_roles
from daecore.server.reads.dating import passage_basis
from daecore.time_utils import UTC_CALENDAR, shown_times

_ENVELOPE = ('tool', 'ok', 'outcome', 'duration_ms', 'code', 'error', 'retryable', 'notices')
_MEMORY_SECTIONS = ('events', 'delivered_queries', 'scores', 'lineage', 'lifecycle', 'hashes', 'bodies', 'provenance')
_PASSAGE_SECTIONS = ('context', 'hashes', 'occurrence', 'scores')
_STATS_SECTIONS = ('attribution', 'classification', 'citations', 'facets', 'links', 'snapshot')
_SCORE_FIELDS = ('facet_posteriors', 'classifier_version', 'tau_version', 'content_types', 'classification')
_CITATION_FIELDS = ('edge_id', 'target_id', 'source_quote', 'source_span', 'target_quote', 'target_span', 'at')
MEMORY_STATE_TIME_PATHS = (('retired_at',), ('adoption', 'at'))
# The times an inspection view shows locally, as key paths; '[]' steps into every list item and '*' into
# every mapping value. A source's timestamps are stored only as UTC instants, so a passage's dates show
# locally too; a date known only to the day names no offset and stays as written.
_SHOWN_TIMES = (
    *(('retirement', *path) for path in MEMORY_STATE_TIME_PATHS), ('adoption', 'at'),
    ('created_at',), ('first_recorded_at',), ('updated_at',), ('invalid_at',), ('revision_first_seen_at',),
    ('date',), ('corpus_date',),
    ('citations', '[]', 'at'), ('notes', '[]', 'at'), ('notes', '[]', 'citations', '[]', 'at'),
    *(('events', 'rows', '[]', *path) for path in EVENT_HEADER_TIME_PATHS),
    ('delivered_queries', 'rows', '[]', 'created_at'),
    # The citations an event keeps whole: one since removed, a past note version's, a correction reason's.
    ('events', 'rows', '[]', 'metadata', 'added', '[]', 'at'),
    ('events', 'rows', '[]', 'metadata', 'citations', '[]', 'at'),
    ('events', 'rows', '[]', 'metadata', 'reason_citations', '[]', 'at'),
    ('events', 'rows', '[]', 'metadata', 'state_after', 'invalid_at'),
    ('events', 'rows', '[]', 'metadata', 'path', '[]', 'invalid_at'),
    *((('events', 'rows', '[]', 'metadata', *base, *field))
      for base in (('snapshot',), ('operation', 'winner_before'))
      for field in (('invalid_at',), ('authors', '[]', 'at'), ('first_recorded', 'created_at'),
                    ('first_recorded', 'carried', '*'), ('provenance', 'producer_history', '[]', 'ts'))),
    ('lifecycle', 'dormant_at'), ('lifecycle', 'auto_long_until'), ('lifecycle', 'basis_event_at'),
    ('lifecycle', 'last_credited_at'), ('lineage', 'correction', 'at'), ('lineage', 'authors', '[]', 'at'),
    ('lineage', 'predecessors', '[]', 'invalid_at'), ('lineage', 'archived_notes', '[]', 'at'),
    ('lineage', 'archived_notes', '[]', 'citations', '[]', 'at'),
    ('provenance', 'continuity', 'first_seen_at'), ('provenance', 'continuity', 'last_seen_at'),
    # Stored metadata: the times Daecore wrote into it, and the date its parser read from the source.
    ('provenance', 'metadata', '_sac_correction', 'at'), ('provenance', 'metadata', '_sac_first_recorded', '*'),
    ('provenance', 'metadata', 'authors', '[]', 'at'), ('provenance', 'metadata', '_daecore_imported_at'),
    ('provenance', 'metadata', '_daecore_source_written_at'), ('provenance', 'metadata', '_daecore_parser_date'),
    ('provenance', 'metadata', 'continuity_provenance', 'first_seen_at'),
    ('provenance', 'metadata', 'continuity_provenance', 'last_seen_at'),
)


@dataclass(frozen=True)
class InspectionExtras:
    """Optional MCP enrichment. Only immutable, observed facts cross here: scalars and tuples of names."""

    creator_client: str | None = None
    creator_model: str | None = None
    corpus_date_basis: str | None = None
    # The inspected item's workspace, by public name.
    workspace: str | None = None
    # The workspaces that saved a memory's exact text, by public name, when more than one did.
    origin_workspaces: tuple[str, ...] = ()


class IncludeError(ValueError):
    """The requested detail is outside this tool or reference lane."""


def include_sections(tool: str, reference: str | None = None) -> tuple[str, ...]:
    if tool == 'inspect':
        if isinstance(reference, str) and reference.startswith(('mem_', 'imp_')):
            return _MEMORY_SECTIONS
        if isinstance(reference, str) and reference.startswith('corp_'):
            return _PASSAGE_SECTIONS
        return ()
    if tool == 'fetch_stats':
        return _STATS_SECTIONS
    if tool == 'browse':
        return ('record_facts', 'full_text', 'totals')
    return ()


def validate_include(tool: str, include, reference: str | None = None) -> frozenset[str]:
    allowed = include_sections(tool, reference)
    if include is None:
        return frozenset()
    valid = (isinstance(include, list) and all(isinstance(name, str) for name in include)
             and len(set(include)) == len(include) and all(name in allowed for name in include))
    if not valid:
        lane = f' ({reference.split("_", 1)[0]} reference)' if tool == 'inspect' and isinstance(reference, str) else ''
        raise IncludeError(f'{tool}{lane} include must be a list of distinct section names; '
                           f'accepted: {", ".join(allowed) or "none for this reference"}')
    return frozenset(include)


class _EvidenceView(TypedDict):
    id: str
    content: str
    roles: list[str] | None


class MemoryInspectionView(_EvidenceView, total=False):
    memory_revision: str
    memory_revisions: dict[str, str]
    retirement: dict[str, Any]
    adoption: dict[str, Any]
    created_by: dict[str, str]
    source_provider: str
    workspace: str
    created_at: str
    first_recorded_at: str
    updated_at: str
    tier: str | None
    attention: str | None
    classification: str
    current: bool
    invalid_at: str
    origin_workspaces: list[str]
    linked_memory_ids: list[str]
    citations: list[dict[str, Any]]
    citations_revision: str
    notes: list[dict[str, Any]]
    replaces: list[str]
    replaced_forgotten: int
    replaced_by: str
    corrected: bool
    events: dict[str, Any]
    delivered_queries: dict[str, Any]
    scores: dict[str, Any]
    lineage: dict[str, Any]
    lifecycle: dict[str, Any]
    hashes: dict[str, Any]
    bodies: dict[str, str]
    continuation: str
    provenance: dict[str, Any]
    more: dict[str, int]


class PassageInspectionView(_EvidenceView, total=False):
    workspace: str
    source_path: str
    section_path: str
    source_document: dict[str, Any]
    archived: bool
    date: str
    date_basis: str
    corpus_date: str
    corpus_date_basis: str
    revision_first_seen_at: str
    context: dict[str, Any]
    hashes: dict[str, Any]
    occurrence: dict[str, Any]
    scores: dict[str, Any]
    more: dict[str, int]


class DocumentInspectionView(TypedDict):
    id: str
    source_path: str
    section_path: str
    content: str
    offset_chars: int
    original_chars: int
    shortened: bool


class DocumentPageView(DocumentInspectionView, total=False):
    workspace: str
    source_document: dict[str, Any]
    archived: bool
    continuation: str


class BrowseItemView(TypedDict, total=False):
    id: str
    memory_revision: str
    recorded_at: str | None
    time_basis: str
    time_precision: str
    roles: list[str] | None
    content: str
    shortened: bool
    source_path: str
    section_path: str
    created_by: dict[str, str]
    source_provider: str
    archived: bool
    workspace_id: str | None
    current: bool
    invalid_at: str
    replaced_by: str


class BrowseFullTextView(TypedDict, total=False):
    id: str
    content: str
    shortened: bool
    original_chars: int


class BrowseView(TypedDict, total=False):
    items: list[BrowseItemView]
    count: int
    cursor: str
    population: dict[str, Any]
    record_facts: list[dict[str, Any]]
    full_text: list[BrowseFullTextView]
    totals: dict[str, Any]
    more: dict[str, int]
    next: str


class StatsView(TypedDict, total=False):
    totals: dict[str, Any]
    groups: dict[str, Any]
    complete: bool
    reason: str
    population: dict[str, Any]
    attribution: dict[str, Any]
    classification: dict[str, Any]
    citations: dict[str, Any]
    facets: dict[str, Any]
    links: dict[str, Any]
    snapshot: dict[str, Any]
    more: list[str]


@lru_cache(maxsize=4)
def _validator(schema):
    from pydantic import TypeAdapter

    return TypeAdapter(schema)


def _result(packet: dict, view: dict, schema) -> dict:
    checked = _validator(schema).validate_python(view, strict=True)
    if checked != view:
        raise ValueError('reply view contains fields outside its declared contract')
    return deepcopy({**{key: value for key, value in packet.items() if key in _ENVELOPE}, **checked})


def _known_creator(value: dict) -> dict[str, str]:
    return {key: value[key] for key in ('client', 'model')
            if isinstance(value.get(key), str) and value[key]}


def _non_null(value: dict, fields) -> dict:
    return {key: value[key] for key in fields if value.get(key) is not None}


def _same_second(first: str | None, second: str | None, calendar) -> bool:
    """Whether two stored times show as the same second in ``calendar``."""
    from daecore.time_utils import parse_time

    first_at, second_at = parse_time(first), parse_time(second)
    if first_at is None or second_at is None:
        return first == second
    return calendar.show(first_at) == calendar.show(second_at)


def _sections(view: dict, sections: dict, include: frozenset[str], *, counts: dict | None = None) -> None:
    more = {}
    for name, value in sections.items():
        if name in include:
            if value is not None:
                view[name] = value
        else:
            size = counts[name] if counts is not None and name in counts else len(value) if value is not None else 0
            if size:
                more[name] = size
    if more:
        view['more'] = more


def inspection_roles(payload: dict) -> list[str] | None:
    """Read the inspected revision's own scores without changing the shared payload."""
    return evidence_roles(payload.get('record') or payload.get('occurrence') or {})


def _citation(entry: dict) -> dict:
    return _non_null(entry, _CITATION_FIELDS)


# A note's references, named as annotate_memory takes them.
_NOTE_FIELDS = (('event_id', 'annotation_event_id'), ('revision', 'annotation_revision'), ('content', 'content'),
                ('at', 'at'))


def _note(note: dict) -> dict:
    shown = {name: note[key] for key, name in _NOTE_FIELDS if key in note}
    if note.get('citations'):
        shown['citations'] = [_citation(entry) for entry in note['citations']]
    # A note's attribution is its latest version's, so an edit names the editor.
    writer = _known_creator(note)
    if writer:
        shown['written_by'] = writer
    return shown


def _events(section: dict, *, notes: list[dict], citations: list[dict]) -> dict:
    """Project duplicates only; older event-only wording remains inspectable."""
    from daecore.memory.records.contracts import MemoryEventType

    known_types = {kind.value for kind in MemoryEventType}
    rows = deepcopy(section.get('rows', []))
    for row in rows:
        kind = row.get('event_type')
        if kind not in known_types:
            continue
        row.pop('schema_version', None)
        metadata = row.get('metadata', {})
        if kind in {'annotated', 'annotation_edited'}:
            pointer = row['event_id'] if kind == 'annotated' else metadata.get('annotation_event_id')
            if any(note['event_id'] == pointer and note['revision'] == metadata.get('revision')
                   and note['content'] == metadata.get('content')
                   and note.get('citations', []) == metadata.get('citations', []) for note in notes):
                metadata.pop('content', None)
                metadata['annotation_event_id'] = pointer
                metadata['citations'] = [{'edge_id': entry['edge_id']} for entry in metadata.get('citations', [])]
        elif kind == 'citations_changed':
            metadata['added'] = [({'edge_id': entry['edge_id']} if entry in citations else entry)
                                 for entry in metadata.get('added', [])]
    return {**section, 'rows': rows}


def _memory_view(payload: dict, include: frozenset[str], extras: InspectionExtras, calendar) -> dict:
    record = payload['record']
    owned = record['id'].startswith('mem_')
    view = {**_non_null(record, ('id', 'memory_revision', 'content', 'created_at')),
            **({'origin_workspaces': list(extras.origin_workspaces)} if extras.origin_workspaces else {}),
            'roles': inspection_roles(payload)}
    for key in ('retirement', 'adoption'):
        if key in payload:
            view[key] = deepcopy(payload[key])
    # Shown only when corrections carried an earlier claim than the record itself, and like the
    # update time, only when it shows a different second than the creation time.
    for key in ('first_recorded_at', 'updated_at'):
        if record.get(key) is not None and not _same_second(record[key], record.get('created_at'), calendar):
            view[key] = record[key]
    if owned:
        creator = _known_creator({'client': extras.creator_client, 'model': extras.creator_model})
        if creator:
            view['created_by'] = creator
        lifecycle = payload.get('lifecycle') or {}
        if 'effective_tier' in lifecycle:
            view['tier'] = lifecycle['effective_tier']
        if 'attention' in lifecycle:
            view['attention'] = lifecycle['attention']
    else:
        provider = (record.get('metadata') or {}).get('_daecore_source_kind')
        if isinstance(provider, str) and provider:
            view['source_provider'] = provider
        if extras.workspace is not None:
            view['workspace'] = extras.workspace
    if record.get('classification') not in (None, 'complete'):
        view['classification'] = record['classification']
    if record.get('current') is False:
        view['current'] = False
        view.update(_non_null(record, ('invalid_at',)))
    if record.get('linked_memory_ids'):
        view['linked_memory_ids'] = record['linked_memory_ids']
    citations = record.get('citations', [])
    if citations:
        view['citations'] = [_citation(entry) for entry in citations]
    view.update(_non_null(record, ('citations_revision',)))
    if 'bodies' in include and payload.get('memory_revisions'):
        view['memory_revisions'] = {key: value for key, value in payload['memory_revisions'].items()
                                    if key in payload.get('expanded_bodies', {})}
    annotations = payload.get('annotations') or {}
    active = annotations.get('active', [])
    if active:
        view['notes'] = [_note(note) for note in active]
    lineage = deepcopy(payload.get('lineage') or {})
    if annotations.get('stale'):
        lineage['archived_notes'] = annotations['stale']
    predecessors = lineage.get('predecessors', [])
    replaces = list(dict.fromkeys([*(prior['id'] for prior in predecessors),
                                  *([lineage['replacement_of']] if lineage.get('replacement_of') else []),
                                  *lineage.get('merge_of', [])]))
    if replaces:
        view.update(replaces=replaces, corrected=True)
    elif lineage.get('correction'):
        # Erasure can remove the references while retained correction evidence stands.
        view['corrected'] = True
    forgotten = forgotten_count(lineage.get('correction'))
    if forgotten:
        view['replaced_forgotten'] = forgotten
    successor = lineage.get('superseded_by')
    if successor:
        view['replaced_by'] = successor
    provenance = {'workspace': extras.workspace} if 'workspace_id' in record else {}
    provenance.update({key: record[key] for key in ('origin', 'origin_subtype', 'continuity') if key in record})
    for key in ('provenance', 'metadata'):
        if record.get(key):
            provenance[key] = record[key]
    hashes = _non_null(record, ('revision_identity',))
    bindings = [{**_non_null(entry, ('edge_id', 'target_binding'))} for entry in citations]
    for note in active:
        bindings.extend({'annotation_event_id': note['event_id'], 'annotation_revision': note['revision'],
                         **_non_null(entry, ('edge_id', 'target_binding'))} for entry in note.get('citations', []))
    if bindings:
        hashes['citations'] = bindings
    shown_notes = [*active, *(annotations.get('stale', []) if 'lineage' in include else [])]
    known_citations = [*citations, *(entry for note in shown_notes for entry in note.get('citations', []))]
    events = _events(payload['events'], notes=shown_notes, citations=known_citations) if 'events' in payload else None
    sections = {
        'events': events, 'delivered_queries': payload.get('delivered_queries'),
        'scores': {key: record[key] for key in _SCORE_FIELDS if key in record},
        'lineage': lineage, 'lifecycle': payload.get('lifecycle'), 'hashes': hashes,
        'bodies': payload.get('expanded_bodies'), 'provenance': provenance,
    }
    body_ids = {prior['id'] for prior in predecessors}
    if successor and (successor == record['id'] or lineage.get('chain_head') != record['id']):
        body_ids.add(successor)
    _sections(view, sections, include, counts={
        'events': len(events.get('rows', [])) if events else 0,
        'delivered_queries': len((payload.get('delivered_queries') or {}).get('rows', [])),
        'bodies': len(payload['expanded_bodies']) if 'expanded_bodies' in payload else
                  lineage.get('predecessors_total', len(predecessors)) + len(body_ids - {p['id'] for p in predecessors}),
    })
    if payload.get('continuation'):
        view['continuation'] = payload['continuation']
    return view


def _passage_view(payload: dict, include: frozenset[str], extras: InspectionExtras) -> dict:
    occurrence = payload['occurrence']
    view = _non_null(occurrence, ('id', 'content'))
    if extras.workspace is not None:
        view['workspace'] = extras.workspace
    view.update(_non_null(occurrence, ('source_path', 'section_path', 'source_document')))
    view['roles'] = inspection_roles(payload)
    if occurrence.get('corpus_state') == 'sealed':
        view['archived'] = True
    for key in ('date', 'corpus_date'):
        if occurrence.get(key) is not None:
            view[key] = occurrence[key]
            basis = extras.corpus_date_basis if key == 'corpus_date' else passage_basis('date', None)
            if basis is not None:
                view[key + '_basis'] = basis
    # When the index first saw this revision of the source; its other index
    # time restarts with every rebuild, so it dates nothing and is left out.
    if occurrence.get('updated_at') is not None:
        view['revision_first_seen_at'] = occurrence['updated_at']
    detail = {key: occurrence[key] for key in (
        'origin', 'origin_subtype', 'governance', 'corpus_state', 'parent_id',
        'passage_ordinal', 'passage_count', 'title', 'source') if key in occurrence}
    if 'workspace_id' in occurrence:
        detail['workspace'] = extras.workspace
    if 'workspace_root' in occurrence:
        detail['workspace_root'] = occurrence['workspace_root']
    _sections(view, {
        'context': payload.get('context'), 'hashes': occurrence.get('identities'),
        'occurrence': detail,
        'scores': {key: occurrence[key] for key in _SCORE_FIELDS if key in occurrence},
    }, include)
    return view


def inspection_view(packet: dict, *, include: frozenset[str], extras: InspectionExtras, calendar=None) -> dict:
    """The inspection's default view with the sections included, the times Daecore wrote shown by
    ``calendar`` (UTC by default) once the duplicate checks have compared their stored values."""
    calendar = calendar or UTC_CALENDAR
    if not packet['ok']:
        return deepcopy(packet)
    payload = packet['inspection']
    if payload.get('lane') == 'links':
        return deepcopy(packet)
    if 'document' in payload:
        document = payload['document']
        view = _non_null(document, ('id', 'source_path', 'section_path', 'source_document', 'content',
                                    'offset_chars', 'original_chars', 'shortened'))
        if extras.workspace is not None:
            view['workspace'] = extras.workspace
        if document.get('corpus_state') == 'sealed':
            view['archived'] = True
        if payload.get('continuation'):
            view['continuation'] = payload['continuation']
        return _result(packet, view, DocumentPageView)
    if 'record' in payload:
        return _result(packet, shown_times(_memory_view(payload, include, extras, calendar), _SHOWN_TIMES, calendar),
                       MemoryInspectionView)
    return _result(packet, shown_times(_passage_view(payload, include, extras), _SHOWN_TIMES, calendar),
                   PassageInspectionView)


def _population(packet: dict) -> dict:
    population = packet.get('population') or {}
    requested = (population.get('filters') or {}).get('id_prefix', ['mem_', 'imp_', 'corp_'])
    lanes = population.get('id_prefix')
    return {'id_prefix': lanes} if lanes is not None and set(lanes) != set(requested) else {}


def stats_view(packet: dict, *, include: frozenset[str], workspace_names: Mapping[str, str]) -> dict:
    from daecore.server.scoping import workspace_name

    if not packet['ok']:
        return deepcopy(packet)
    view = {key: packet[key] for key in ('totals', 'groups') if key in packet}
    groups = view.get('groups')
    if groups and 'origin_workspace' in groups['dimensions']:
        # A bucket keyed by workspace names it as every reply does.
        view['groups'] = {**groups, 'buckets': [
            {**bucket, 'key': {**bucket['key'], 'origin_workspace': workspace_name(
                bucket['key']['origin_workspace'], workspace_names)}}
            for bucket in groups['buckets']
        ]}
    if packet.get('complete') is False:
        view['complete'] = False
        view.update(_non_null(packet, ('reason',)))
    if population := _population(packet):
        view['population'] = population
    # Explanatory strings have known locations. Bucket keys and retained data
    # are opaque; a field called "note" inside a grouping key is still data.
    sections = {key: {field: value for field, value in packet[key].items() if field not in {'unit', 'note'}}
                for key in _STATS_SECTIONS if key in packet}
    view.update({key: value for key, value in sections.items() if key in include})
    if available := [key for key in _STATS_SECTIONS if key not in include]:
        view['more'] = available
    return _result(packet, view, StatsView)


def browse_view(packet: dict, *, include: frozenset[str], classifier_installed: bool = True) -> dict:
    if not packet['ok']:
        return deepcopy(packet)
    items, facts = [], []
    # Whole bodies make the preview of each one redundant.
    previews = 'full_text' not in include
    for item in packet['items']:
        shown = {key: item[key] for key in ('id', 'memory_revision', 'recorded_at', 'time_basis', 'roles') if key in item}
        # An instant is the default precision; a date known only to the day says so.
        if item.get('time_precision') == 'day':
            shown['time_precision'] = 'day'
        if previews and 'content' in item:
            shown['content'] = item['content']
            if item.get('shortened'):
                shown['shortened'] = True
        shown.update(_non_null(item, ('source_path', 'section_path', 'source_provider')))
        if item.get('archived'):
            shown['archived'] = True
        if 'workspace_id' in item:
            # The rendering names it, or leaves it out for the reply's own workspace.
            shown['workspace_id'] = item['workspace_id']
        if item.get('current') is False:
            shown['current'] = False
            shown.update(_non_null(item, ('invalid_at', 'replaced_by')))
        if item['id'].startswith('mem_'):
            if creator := _known_creator(item.get('created_by') or {}):
                shown['created_by'] = creator
        fact_keys = ('classification', 'citations', 'lifecycle', 'tier') if classifier_installed else (
            'citations', 'lifecycle', 'tier',
        )
        fact = {key: item[key] for key in fact_keys if key in item}
        if fact:
            facts.append({'id': item['id'], **fact})
        items.append(shown)
    view = {'items': items, 'count': packet['count']}
    if packet.get('next'):
        view['next'] = packet['next']
    if packet.get('cursor') is not None:
        view['cursor'] = packet['cursor']
    if population := _population(packet):
        view['population'] = population
    # Totals exist only when asked for, so they never count as more to ask for.
    _sections(view, {'record_facts': facts, 'full_text': packet.get('full_text'), 'totals': packet.get('totals')},
              include)
    return _result(packet, view, BrowseView)
