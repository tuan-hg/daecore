"""Pure MCP detail views; shared read payloads and saved outcomes stay intact.

``more`` names available omitted sections; meaningful totals stay with their
data. Browse's ``record_facts`` holds nonempty rows keyed by item id in result
order. Explicit ``full_text`` replaces previews with whole bodies in that
same order. Hidden pages expose no cursor.

Body availability comes from the producer's admitted snapshot and the
correction facts it already read, so offering `bodies` loads no body and walks
no chain; unavailable records are never inferred from a dangling pointer.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass

from daecore.classifier.labels import evidence_roles
from daecore.evidence_dates import passage_basis
from daecore.memory.name_support import NAME_DETAILS_TIME_PATHS
from daecore.memory.read_facts import CORRECTION_TIME_PATHS, MemoryDecisionFacts
from daecore.memory.records.continuity_provenance import CONTINUITY_PROVENANCE_KEY
from daecore.memory.records.contracts import EVENT_HEADER_TIME_PATHS
from daecore.memory.records.origin_rights import (
    CHUNK_COUNT_KEY,
    CHUNK_HASH_KEY,
    CHUNK_INDEX_KEY,
    CONTENT_HASH_KEY,
    MIRRORED_EVIDENCE_KEYS,
    PARSER_SECTION_PATH_KEY,
    PROVENANCE_KEY,
    SOURCE_KIND_KEY,
    SOURCE_RELATIVE_PATH_KEY,
    SOURCE_WRITTEN_AT_KEY,
)
from daecore.read_vocabulary import NUMBERS
from daecore.server.reply_contracts import (
    BROWSE_DETAIL,
    ENVELOPE_FIELDS,
    MEMORY_DETAIL,
    PASSAGE_DETAIL,
    STATS_DETAIL,
    BrowseView,
    CorrectionInspectionView,
    DocumentPageView,
    LinkInspectionView,
    MemoryInspectionView,
    PassageInspectionView,
    StatsView,
    origin_detail,
    select_details,
    validate_result,
)
from daecore.time_utils import UTC_CALENDAR, shown_times

_SCORE_FIELDS = ('facet_posteriors', 'classifier_version', 'tau_version', 'content_types', 'classification')
_CITATION_FIELDS = ('edge_id', 'target_id', 'source_quote', 'source_span', 'target_quote', 'target_span', 'at')
MEMORY_STATE_TIME_PATHS = (('retired_at',), ('adoption', 'at'))
# The times an inspection view shows locally, as key paths; '[]' steps into every list item and '*' into
# every mapping value. A source's timestamps are stored only as UTC instants, so a passage's dates show
# locally too; a date known only to the day names no offset and stays as written.
_SHOWN_TIMES = (
    *NAME_DETAILS_TIME_PATHS,
    *CORRECTION_TIME_PATHS, ('lineage', 'events', '[]', 'at'),
    *(('retirement', *path) for path in MEMORY_STATE_TIME_PATHS), ('adoption', 'at'),
    ('created_at',), ('first_recorded_at',), ('updated_at',), ('invalid_at',), ('revision_first_seen_at',),
    ('date',), ('corpus_date',), ('recorded_at',),
    ('body_dates', '*', 'recorded_at'), ('context', 'parent', 'recorded_at'),
    ('context', 'siblings', '[]', 'recorded_at'),
    ('citations', '[]', 'at'), ('notes', '[]', 'at'),
    *(('events', 'rows', '[]', *path) for path in EVENT_HEADER_TIME_PATHS),
    ('delivered_queries', 'rows', '[]', 'created_at'),
    # The citations an event keeps whole: those an edit added, since removed.
    ('events', 'rows', '[]', 'metadata', 'added', '[]', 'at'),
    ('events', 'rows', '[]', 'metadata', 'state_after', 'invalid_at'),
    ('events', 'rows', '[]', 'metadata', 'path', '[]', 'invalid_at'),
    *((('events', 'rows', '[]', 'metadata', *base, *field))
      for base in (('snapshot',), ('operation', 'winner_before'))
      for field in (('invalid_at',), ('authors', '[]', 'at'), ('first_recorded', 'created_at'),
                    ('first_recorded', 'carried', '*'), ('provenance', 'producer_history', '[]', 'ts'))),
    ('lifecycle_details', 'dormant_at'), ('lifecycle_details', 'auto_long_until'),
    ('lifecycle_details', 'basis_event_at'), ('lifecycle_details', 'last_credited_at'),
    ('provenance', 'continuity', 'first_seen_at'), ('provenance', 'continuity', 'last_seen_at'),
    # Stored metadata: the times Daecore wrote into it, and the date its parser read from the source.
    ('provenance', 'metadata', '_sac_correction', 'at'), ('provenance', 'metadata', '_sac_first_recorded', '*'),
    ('provenance', 'metadata', 'authors', '[]', 'at'), ('provenance', 'metadata', '_daecore_imported_at'),
    ('provenance', 'metadata', '_daecore_source_written_at'), ('provenance', 'metadata', '_daecore_parser_date'),
    ('provenance', 'metadata', 'continuity_provenance', 'first_seen_at'),
    ('provenance', 'metadata', 'continuity_provenance', 'last_seen_at'),
)
# Stored metadata another field of the reply shows, by that field; provenance leaves each out while it shows.
_SHOWN_METADATA = (('source_path', SOURCE_RELATIVE_PATH_KEY), ('section_path', PARSER_SECTION_PATH_KEY),
                   ('source_provider', SOURCE_KIND_KEY))
# An imported memory's hashes of its whole file and of its own words, by the name `hashes` shows them under.
_FILE_HASHES = (('file_hash', CONTENT_HASH_KEY), ('piece_hash', CHUNK_HASH_KEY))


@dataclass(frozen=True)
class InspectionExtras:
    """Optional MCP enrichment. Only immutable, observed facts cross here: scalars and tuples of names."""

    # The inspected item's workspace, by public name.
    workspace: str | None = None
    # The workspaces that saved a memory's exact text, by public name, when more than one did.
    origin_workspaces: tuple[str, ...] = ()


def _result(packet: dict, view: dict, schema) -> dict:
    checked = validate_result(view, schema, label='reply view')
    return deepcopy({**{key: value for key, value in packet.items() if key in ENVELOPE_FIELDS}, **checked})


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


def inspection_roles(payload: dict) -> list[str] | None:
    """Read the inspected revision's own scores without changing the shared payload."""
    return evidence_roles(payload.get('record') or payload.get('occurrence') or {})


def _citation(entry: dict, facts: dict) -> dict:
    """One citation: what it cites, then ``facts`` (its condition unless current, its file and any move), then its quotes."""
    return {**_non_null(entry, _CITATION_FIELDS[:2]), **facts, **_non_null(entry, _CITATION_FIELDS[2:])}


# A note's references, named as annotate_memory takes them.
_NOTE_FIELDS = (('note_id', 'note_id'), ('content', 'content'), ('at', 'at'))


def _note(note: dict) -> dict:
    shown = {name: note[key] for key, name in _NOTE_FIELDS if key in note}
    # A note names who last wrote it, so an edit names the editor.
    writer = _known_creator(note)
    if writer:
        shown['written_by'] = writer
    return shown


def _events(section: dict, *, citations: list[dict]) -> dict:
    """Name a citation the memory still holds by its edge id; the rest stays as recorded."""
    from daecore.memory.records.contracts import MemoryEventType

    known_types = {kind.value for kind in MemoryEventType}
    rows = deepcopy(section.get('rows', []))
    for row in rows:
        kind = row.get('event_type')
        if kind not in known_types:
            continue
        row.pop('schema_version', None)
        metadata = row.get('metadata', {})
        if kind == 'citations_changed':
            metadata['added'] = [({'edge_id': entry['edge_id']} if entry in citations else entry)
                                 for entry in metadata.get('added', [])]
    return {**section, 'rows': rows}


def _memory_view(payload: dict, include: frozenset[str], extras: InspectionExtras, calendar, body: bool) -> dict:
    """A memory's default view, its fields added in the order a reader meets them, then the sections asked for."""
    record = payload['record']
    view = {**_non_null(record, ('id', 'memory_revision', 'content', 'created_at') if body else (
                'id', 'memory_revision', 'created_at')),
            'recorded_at': record['recorded_at'], 'time_basis': record['time_basis'],
            **origin_detail(extras.origin_workspaces, full='provenance' in include),
            'roles': inspection_roles(payload)}
    view.update({key: value for key, value in payload.get('read_facts', {}).items()
                 if key in MemoryDecisionFacts.__annotations__})
    if extras.workspace is not None:
        view['workspace'] = extras.workspace
    for key in ('retirement', 'adoption'):
        if key in payload:
            view[key] = deepcopy(payload[key])
    # Shown only when corrections carried an earlier claim than the record itself, and like the
    # update time, only when it shows a different second than the creation time.
    for key in ('first_recorded_at', 'updated_at'):
        if record.get(key) is not None and not _same_second(record[key], record.get('created_at'), calendar):
            view[key] = record[key]
    view.update(_authorship(payload, record, extras))
    view.update(_piece(payload))
    view.update(_memory_state(record))
    view.update(_citations_and_bodies(payload, record, include))
    active = (payload.get('annotations') or {}).get('active', [])
    if active:
        view['notes'] = [_note(note) for note in active]
    sections, availability = _memory_sections(payload, record, extras, view, include)
    select_details(MEMORY_DETAIL, view, sections, include, availability=availability)
    if payload.get('continuation'):
        view['continuation'] = payload['continuation']
    return view


def _authorship(payload: dict, record: dict, extras: InspectionExtras) -> dict:
    """Who wrote an owned memory and where it stands in its lifecycle; for imported memory, the tool it came from."""
    shown = {}
    if record['id'].startswith('mem_'):
        if creator := _known_creator(payload.get('created_by') or {}):
            shown['created_by'] = creator
        lifecycle = payload.get('lifecycle') or {}
        if 'effective_tier' in lifecycle:
            shown['tier'] = lifecycle['effective_tier']
        if 'attention' in lifecycle:
            shown['lifecycle'] = lifecycle['attention']
    else:
        provider = (record.get('metadata') or {}).get(SOURCE_KIND_KEY)
        if isinstance(provider, str) and provider:
            shown['source_provider'] = provider
    return shown


def _piece(payload: dict) -> dict:
    """An imported memory's file and heading, and its place among its file's pieces when there are several."""
    piece = payload.get('piece') or {}
    shown = _non_null(piece, ('source_path', 'section_path'))
    if piece.get('count', 1) > 1:
        shown['piece'] = _non_null(piece, ('number', 'count', 'previous_id', 'next_id'))
    return shown


def _memory_state(record: dict) -> dict:
    """An unfinished classification, a memory that is no longer current, and the memories it links to."""
    shown = {}
    if record.get('classification') not in (None, 'complete'):
        shown['classification'] = record['classification']
    if record.get('current') is False:
        shown['current'] = False
        shown.update(_non_null(record, ('invalid_at',)))
    if record.get('linked_memory_ids'):
        shown['linked_memory_ids'] = record['linked_memory_ids']
    return shown


def _citations_and_bodies(payload: dict, record: dict, include: frozenset[str]) -> dict:
    """The memory's citations and the files its text keeps watched, and the revisions and dates of the
    bodies shown."""
    shown = {}
    citations = record.get('citations', [])
    if citations:
        facts = payload.get('citation_facts') or {}
        shown['citations'] = [_citation(entry, facts.get(entry['edge_id'], {})) for entry in citations]
    if payload.get('watched_files'):
        shown['watched_files'] = payload['watched_files']
    expanded = payload.get('expanded_bodies', {})
    for key in ('memory_revisions', 'body_dates'):
        if 'bodies' in include and payload.get(key):
            shown[key] = {memory_id: value for memory_id, value in payload[key].items() if memory_id in expanded}
    return shown


def _memory_sections(payload: dict, record: dict, extras: InspectionExtras, view: dict,
                     include: frozenset[str]) -> tuple[dict, dict]:
    """The detail sections a memory can show, and which of them hold anything.

    A section the read did not produce is absent, never shown empty: a page
    after lineage finished, or an imported memory, which has no lineage.
    """
    citations = record.get('citations', [])
    lineage = deepcopy(payload['lineage']) if 'lineage' in payload else None
    hashes = _non_null(record, ('revision_identity',))
    file_hashes = _file_hashes(record)
    hashes.update(file_hashes)
    bindings = [{**_non_null(entry, ('edge_id', 'target_binding'))} for entry in citations]
    if bindings:
        hashes['citations'] = bindings
    events = _events(payload['events'], citations=citations) if 'events' in payload else None
    sections = {
        'events': events, 'delivered_queries': payload.get('delivered_queries'),
        'scores': {key: record[key] for key in _SCORE_FIELDS if key in record},
        'lineage': lineage, 'lifecycle_details': payload.get('lifecycle'), 'hashes': hashes,
        'bodies': payload.get('expanded_bodies'),
        # A hash leaves provenance only for a reply that shows it under `hashes`.
        'provenance': _provenance(payload, record, extras, view, moved={
            key for name, key in _FILE_HASHES if name in file_hashes and 'hashes' in include}),
        'code_references': payload.get('code_references'),
    }
    # A section read only for its count holds what that count says.
    availability = {
        'events': bool((payload.get('events') or {}).get('total')),
        'delivered_queries': bool((payload.get('delivered_queries') or {}).get('total')),
        'bodies': bool(payload.get('other_wording')),
        'lineage': bool(payload.get('read_facts', {}).get('correction') or lineage),
        # The default view's support counts the missing names this section details.
        'code_references': bool((payload.get('read_facts', {}).get('support') or {}).get('code_references')),
    }
    return sections, availability


def _file_hashes(record: dict) -> dict:
    """An imported memory's hashes of its whole file and of its own words."""
    if record.get('origin') != 'imported':
        return {}
    metadata = record.get('metadata') or {}
    return {name: metadata[key] for name, key in _FILE_HASHES if isinstance(metadata.get(key), str)}


def _provenance(payload: dict, record: dict, extras: InspectionExtras, view: dict, *, moved: set[str]) -> dict:
    """Where a memory came from, each fact once.

    Stored data stays exact under ``provenance`` and ``metadata``, less what
    this same reply shows elsewhere with the same value: a transfer's record
    keeps the fields ``continuity`` does not show, and an imported memory
    leaves out evidence that copies its own metadata, ``moved`` hashes, and
    the keys another field states. Any other memory's stored data is whole.
    """
    shown = {'workspace': extras.workspace} if 'workspace_id' in record else {}
    shown.update({key: record[key] for key in ('origin', 'origin_subtype', 'continuity') if key in record})
    metadata = dict(record.get('metadata') or {})
    evidence = dict(record.get('provenance') or {})
    continuity, transfer = record.get('continuity'), metadata.get(CONTINUITY_PROVENANCE_KEY)
    if isinstance(continuity, dict) and isinstance(transfer, dict):
        rest = {key: value for key, value in transfer.items() if key not in continuity or continuity[key] != value}
        metadata.pop(CONTINUITY_PROVENANCE_KEY)
        if rest:
            metadata[CONTINUITY_PROVENANCE_KEY] = rest
    if record.get('origin') == 'imported':
        evidence = {key: value for key, value in evidence.items()
                    if (copied := MIRRORED_EVIDENCE_KEYS.get(key)) not in metadata or metadata[copied] != value}
        for key in moved | _stated_elsewhere(payload, record, view, metadata):
            metadata.pop(key, None)
    for key, value in (('provenance', evidence), ('metadata', metadata)):
        if value:
            shown[key] = value
    return shown


def _stated_elsewhere(payload: dict, record: dict, view: dict, metadata: dict) -> set[str]:
    """The stored keys of an imported memory whose fact another field of this reply states."""
    stated = {key for field, key in _SHOWN_METADATA if field in view}
    # The piece states its position: a `piece` field, or for a whole file, none.
    if 'number' in (payload.get('piece') or {}):
        stated |= {CHUNK_INDEX_KEY, CHUNK_COUNT_KEY}
    if record.get('time_basis') == 'source_written':
        stated.add(SOURCE_WRITTEN_AT_KEY)
    if metadata.get(PROVENANCE_KEY) == f"{record.get('origin')}:{record.get('origin_subtype')}":
        stated.add(PROVENANCE_KEY)
    return stated


def _passage_view(payload: dict, include: frozenset[str], extras: InspectionExtras, body: bool) -> dict:
    occurrence = payload['occurrence']
    view = _non_null(occurrence, ('id', 'content') if body else ('id',))
    view.update(recorded_at=occurrence['recorded_at'], time_basis=occurrence['time_basis'])
    if extras.workspace is not None:
        view['workspace'] = extras.workspace
    view.update(_non_null(occurrence, ('source_path', 'section_path', 'source_document')))
    view['roles'] = inspection_roles(payload)
    for key in ('date', 'corpus_date'):
        if occurrence.get(key) is not None:
            view[key] = occurrence[key]
            basis = occurrence.get('corpus_date_basis') if key == 'corpus_date' else passage_basis('date', None)
            if basis is not None:
                view[key + '_basis'] = basis
    # When the index first saw this revision of the source; its other index
    # time restarts with every rebuild, so it dates nothing and is left out.
    if occurrence.get('updated_at') is not None:
        view['revision_first_seen_at'] = occurrence['updated_at']
    detail = {key: occurrence[key] for key in (
        'origin', 'origin_subtype', 'governance', 'corpus_state',
        'passage_ordinal', 'passage_count', 'title', 'source') if key in occurrence}
    if 'workspace_id' in occurrence:
        detail['workspace'] = extras.workspace
    if 'workspace_root' in occurrence:
        detail['workspace_root'] = occurrence['workspace_root']
    context = payload.get('context') or {}
    select_details(PASSAGE_DETAIL, view, {
        'context': context, 'hashes': occurrence.get('identities'),
        'occurrence': detail,
        'scores': {key: occurrence[key] for key in _SCORE_FIELDS if key in occurrence},
    }, include, availability={'context': bool(context.get('parent') or context.get('siblings'))})
    return view


def inspection_view(packet: dict, *, include: frozenset[str], extras: InspectionExtras, calendar=None,
                    body: bool = True) -> dict:
    """The inspection's default view with the sections included, the times Daecore wrote shown by
    ``calendar`` (UTC by default) once the duplicate checks have compared their stored values.
    Without ``body`` the item's own text is left out."""
    calendar = calendar or UTC_CALENDAR
    if not packet['ok']:
        return deepcopy(packet)
    payload = packet['inspection']
    if payload.get('lane') == 'links':
        page = payload['links']
        view = {'of': page['of'], 'items': page['items'],
                **({'continuation': page['continuation']} if page.get('continuation') else {})}
        return _result(packet, shown_times(view, (('of', 'recorded_at'),), calendar), LinkInspectionView)
    if payload.get('lane') == 'correction':
        return _result(packet, shown_times(deepcopy(payload['correction']), (
            ('at',), ('undone_at',), ('notes_left', '*', 'items', '[]', 'at')), calendar),
                       CorrectionInspectionView)
    if 'document' in payload:
        document = payload['document']
        shown = ('id', 'source_path', 'section_path', 'source_document', 'content', 'offset_chars',
                 'original_chars', 'shortened', 'recorded_at', 'time_basis')
        if not body:
            shown = tuple(name for name in shown if name not in ('content', 'offset_chars', 'shortened'))
        view = _non_null(document, shown)
        if extras.workspace is not None:
            view['workspace'] = extras.workspace
        if payload.get('continuation'):
            view['continuation'] = payload['continuation']
        return _result(packet, shown_times(view, (('recorded_at',),), calendar), DocumentPageView)
    if 'record' in payload:
        return _result(packet, shown_times(_memory_view(payload, include, extras, calendar, body), _SHOWN_TIMES,
                                           calendar), MemoryInspectionView)
    return _result(packet, shown_times(_passage_view(payload, include, extras, body), _SHOWN_TIMES, calendar),
                   PassageInspectionView)


def _exact_metadata(packet: dict) -> dict:
    return {'files_checked_at': packet['files_checked_at']} if packet.get('files_checked_at') is not None else {}


def stats_view(packet: dict, *, include: frozenset[str], workspace_names: Mapping[str, str]) -> dict:
    from daecore.server.scoping import workspace_name

    if not packet['ok']:
        return deepcopy(packet)
    view = {key: packet[key] for key in ('totals', 'measure', 'groups', 'cursor') if key in packet}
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
    view.update(_exact_metadata(packet))
    # Explanatory strings have known locations. Bucket keys and retained data
    # are opaque; a field called "note" inside a grouping key is still data.
    sections = {key: {field: value for field, value in packet[key].items() if field not in {'unit', 'note'}}
                for key in STATS_DETAIL.sections if key in packet}
    # A count of links takes no report, so it offers none.
    select_details(STATS_DETAIL, view, sections, include,
                   availability=dict.fromkeys(STATS_DETAIL.sections, packet.get('unit') != 'links'))
    return _result(packet, view, StatsView)


def browse_view(packet: dict, *, include: frozenset[str], classifier_installed: bool) -> dict:
    if not packet['ok']:
        return deepcopy(packet)
    items, facts = [], []
    # Whole bodies make the preview of each one redundant.
    previews = 'full_text' not in include
    for item in packet['items']:
        if 'from' in item:
            # A listed link already holds only what it shows.
            items.append(deepcopy(item))
            continue
        shown = {key: item[key] for key in ('id', 'memory_revision', 'recorded_at', 'time_basis', 'roles') if key in item}
        shown.update({key: item[key] for key in MemoryDecisionFacts.__annotations__ if key in item})
        if item.get('origin_workspace_ids'):
            shown['origin_workspace_ids'] = item['origin_workspace_ids']
        # An instant is the default precision; a date known only to the day says so.
        if item.get('time_precision') == 'day':
            shown['time_precision'] = 'day'
        if previews and 'content' in item:
            shown['content'] = item['content']
            if item.get('shortened'):
                shown['shortened'] = True
        if 'annotations' in item:
            shown['annotations'] = deepcopy(item['annotations'])
        shown.update(_non_null(item, ('source_path', 'section_path', 'source_provider', 'named_file', 'named_file_match',
                                      'matched_note')))
        if 'workspace_id' in item:
            # The rendering names it, or leaves it out for the reply's own workspace.
            shown['workspace_id'] = item['workspace_id']
        if item.get('current') is False:
            shown['current'] = False
            shown.update(_non_null(item, ('invalid_at', 'replaced_by')))
        if packet.get('order') in NUMBERS:
            # The number the list is ordered by.
            shown[packet['order']] = item[packet['order']]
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
    if packet.get('cursor') is not None:
        view['cursor'] = packet['cursor']
    view.update(_exact_metadata(packet))
    # Each listed item's numbers for every link condition, in the conditions' order.
    counts = [{'id': item['id'], **item['link_counts']} for item in packet['items'] if 'link_counts' in item]
    # Totals exist only when asked for, so they never count as more to ask for.
    select_details(BROWSE_DETAIL, view, {'record_facts': facts, 'link_counts': counts,
                                         'full_text': packet.get('full_text'), 'totals': packet.get('totals')},
                   include, availability={'link_counts': bool(counts), 'full_text': any(
                       body['content'] != next((item.get('content') for item in items if item['id'] == body['id']), None)
                       for body in packet.get('full_text', ())
                   )})
    return _result(packet, view, BrowseView)
