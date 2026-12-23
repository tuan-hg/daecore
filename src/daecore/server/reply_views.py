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

from daecore.memory.canonical.recall_returns import RecallReturnFacts
from daecore.memory.code_references.support import NAME_DETAILS_TIME_PATHS
from daecore.memory.read_facts import READ_FACT_TIME_PATHS, MemoryDecisionFacts
from daecore.memory.records.continuity_provenance import CONTINUITY_PROVENANCE_KEY
from daecore.memory.records.origin_rights import (
    CHUNK_HASH_KEY,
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

_CITATION_FIELDS = ('edge_id', 'target_id', 'source_quote', 'source_span', 'target_quote', 'target_span', 'at')
MEMORY_STATE_TIME_PATHS = (('retired_at',), ('adoption', 'at'))
# The times an inspection view shows locally, as key paths; '[]' steps into every list item and '*' into
# every mapping value. A source's timestamps are stored only as UTC instants, so a passage's dates show
# locally too; a date known only to the day names no offset and stays as written.
_SHOWN_TIMES = (
    *NAME_DETAILS_TIME_PATHS,
    *READ_FACT_TIME_PATHS, ('lineage', 'events', '[]', 'at'), ('lineage', 'corrections_with_forgotten_predecessors', '[]', 'at'),
    *(('retirement', *path) for path in MEMORY_STATE_TIME_PATHS), ('adoption', 'at'),
    ('created_at',), ('first_recorded_at',), ('updated_at',), ('invalid_at',), ('revision_first_seen_at',),
    ('corpus_date',), ('recorded_at',),
    ('last_returned_by_recall',),
    ('body_dates', '*', 'recorded_at'),
    ('context', 'siblings', '[]', 'recorded_at'),
    ('citations', '[]', 'at'), ('notes', '[]', 'at'),
    ('events', 'rows', '[]', 'created_at'),
    ('delivered_queries', 'rows', '[]', 'created_at'),
    # The citations an event keeps whole: those an edit added, since removed.
    ('events', 'rows', '[]', 'metadata', 'added', '[]', 'at'),
    ('provenance', 'continuity', 'first_seen_at'), ('provenance', 'continuity', 'last_seen_at'),
    # Stored metadata: the times Daecore wrote into it.
    ('provenance', 'metadata', 'authors', '[]', 'at'), ('provenance', 'metadata', '_daecore_imported_at'),
    ('provenance', 'metadata', '_daecore_source_written_at'),
    ('provenance', 'metadata', 'continuity_provenance', 'first_seen_at'),
    ('provenance', 'metadata', 'continuity_provenance', 'last_seen_at'),
)
# Stored metadata another field of the reply shows, by that field; provenance leaves each out while it shows.
_SHOWN_METADATA = (('source_path', SOURCE_RELATIVE_PATH_KEY), ('section_path', PARSER_SECTION_PATH_KEY),
                   ('source_provider', SOURCE_KIND_KEY))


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


def _present(value: dict, fields) -> dict:
    return {key: value[key] for key in fields if key in value}


def _creator(value: dict) -> dict:
    creator = _known_creator(value.get('created_by') or {})
    return {'created_by': creator} if creator else {}


def _workspace(extras: InspectionExtras) -> dict:
    return {'workspace': extras.workspace} if extras.workspace is not None else {}


def _same_second(first: str | None, second: str | None, calendar) -> bool:
    """Whether two stored times show as the same second in ``calendar``."""
    from daecore.time_utils import parse_time

    first_at, second_at = parse_time(first), parse_time(second)
    if first_at is None or second_at is None:
        return first == second
    return calendar.show(first_at) == calendar.show(second_at)


def _citation(entry: dict, facts: dict) -> dict:
    """One citation: what it cites, then ``facts`` (its condition unless current, its file and any move), then its quotes.
    A source file is named by its path alone, since its id opens nothing."""
    from daecore.memory.records.citations import quoted_source

    named = _CITATION_FIELDS[:2] if quoted_source(entry) is None else _CITATION_FIELDS[:1]
    return {**_non_null(entry, named), **facts, **_non_null(entry, _CITATION_FIELDS[2:])}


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
            **origin_detail(extras.origin_workspaces, full='provenance' in include)}
    view.update({key: value for key, value in payload.get('read_facts', {}).items()
                 if key in MemoryDecisionFacts.__annotations__})
    view.update(_workspace(extras))
    view.update(deepcopy(_present(payload, ('retirement', 'adoption'))))
    view.update(_other_dates(record, calendar))
    view.update(_authorship(payload, record))
    view.update(payload.get('recall_returns', {}))
    view.update(_piece(payload))
    view.update(_memory_state(record))
    view.update(_citations(payload, record))
    if 'bodies' in include:
        view.update(_body_facts(payload))
    active = (payload.get('annotations') or {}).get('active', [])
    if active:
        view['notes'] = [_note(note) for note in active]
    sections, availability = _memory_sections(payload, record, extras, view, include)
    select_details(MEMORY_DETAIL, view, sections, include, availability=availability)
    view.update(_continuation(payload))
    return view


def _other_dates(record: dict, calendar) -> dict:
    """When the claim was first recorded, if corrections carried an earlier one, and when the record was updated: each
    only when it shows a different second than the creation time."""
    return {key: record[key] for key in ('first_recorded_at', 'updated_at')
            if record.get(key) is not None and not _same_second(record[key], record.get('created_at'), calendar)}


def _authorship(payload: dict, record: dict) -> dict:
    """Who wrote an owned memory; for imported memory, the tool it came from."""
    if record['id'].startswith('mem_'):
        return _creator(payload)
    provider = (record.get('metadata') or {}).get(SOURCE_KIND_KEY)
    return {'source_provider': provider} if isinstance(provider, str) and provider else {}


def _piece(payload: dict) -> dict:
    """An imported memory's file and heading, and its place among its file's pieces when there are several."""
    piece = payload.get('piece') or {}
    shown = _non_null(piece, ('source_path', 'section_path'))
    if piece.get('count', 1) > 1:
        shown['piece'] = _non_null(piece, ('number', 'count', 'previous_id', 'next_id'))
    return shown


def _memory_state(record: dict) -> dict:
    """Whether the memory is no longer current, and the memories it links to."""
    shown = {}
    if record.get('current') is False:
        shown['current'] = False
        shown.update(_non_null(record, ('invalid_at',)))
    if record.get('linked_memory_ids'):
        shown['linked_memory_ids'] = record['linked_memory_ids']
    return shown


def _citations(payload: dict, record: dict) -> dict:
    """The memory's citations and the files its text keeps watched."""
    shown = {}
    citations = record.get('citations', [])
    if citations:
        facts = payload.get('citation_facts') or {}
        shown['citations'] = [_citation(entry, facts.get(entry['edge_id'], {})) for entry in citations]
    if payload.get('watched_files'):
        shown['watched_files'] = payload['watched_files']
    return shown


def _body_facts(payload: dict) -> dict:
    """The revisions and dates of the bodies shown."""
    expanded = payload.get('expanded_bodies', {})
    return {key: {memory_id: value for memory_id, value in payload[key].items() if memory_id in expanded}
            for key in ('memory_revisions', 'body_dates') if payload.get(key)}


def _memory_sections(payload: dict, record: dict, extras: InspectionExtras, view: dict,
                     include: frozenset[str]) -> tuple[dict, dict]:
    """The detail sections a memory can show, and which of them hold anything.

    A section the read did not produce is absent, never shown empty: a page
    after lineage finished, or an imported memory, which has no lineage.
    """
    citations = record.get('citations', [])
    lineage = deepcopy(payload['lineage']) if 'lineage' in payload else None
    hashes = _non_null(record, ('revision_identity',))
    file_hashes = _file_hashes(payload, record)
    hashes.update(file_hashes)
    bindings = [{**_non_null(entry, ('edge_id', 'target_binding'))} for entry in citations]
    if bindings:
        hashes['citations'] = bindings
    events = _events(payload['events'], citations=citations) if 'events' in payload else None
    sections = {
        'events': events, 'delivered_queries': payload.get('delivered_queries'),
        'lineage': lineage, 'hashes': hashes,
        'bodies': payload.get('expanded_bodies'),
        # The piece's hash leaves provenance only for a reply that shows it under `hashes`.
        'provenance': _provenance(record, extras, view, moved=(
            {CHUNK_HASH_KEY} if 'piece_hash' in file_hashes and 'hashes' in include else set())),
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


def _file_hashes(payload: dict, record: dict) -> dict:
    """An imported memory's hashes of its file's accepted version, while the memory has a place there, and of
    its own words."""
    if record.get('origin') != 'imported':
        return {}
    hashes = {}
    if isinstance(file_hash := (payload.get('piece') or {}).get('file_hash'), str):
        hashes['file_hash'] = file_hash
    if isinstance(piece_hash := (record.get('metadata') or {}).get(CHUNK_HASH_KEY), str):
        hashes['piece_hash'] = piece_hash
    return hashes


def _provenance(record: dict, extras: InspectionExtras, view: dict, *, moved: set[str]) -> dict:
    """Where a memory came from, each fact once.

    Stored data stays exact under ``provenance`` and ``metadata``, less what
    this same reply shows elsewhere with the same value: a transfer's record
    keeps the fields ``continuity`` does not show, and an imported memory
    leaves out evidence that copies its own metadata, ``moved`` hashes, and
    the keys another field states. Any other memory's stored data is whole.
    """
    shown = {'workspace': extras.workspace} if 'workspace_id' in record else {}
    shown.update({key: record[key] for key in ('origin', 'origin_subtype', 'continuity') if key in record})
    metadata = _without_continuity(record)
    evidence = dict(record.get('provenance') or {})
    if record.get('origin') == 'imported':
        evidence = {key: value for key, value in evidence.items()
                    if (copied := MIRRORED_EVIDENCE_KEYS.get(key)) not in metadata or metadata[copied] != value}
        stated = moved | _stated_elsewhere(record, view, metadata)
        metadata = {key: value for key, value in metadata.items() if key not in stated}
    return {**shown, **({'provenance': evidence} if evidence else {}), **({'metadata': metadata} if metadata else {})}


def _without_continuity(record: dict) -> dict:
    """A memory's stored metadata, a transfer's record in it cut to the fields ``continuity`` does not show."""
    metadata = dict(record.get('metadata') or {})
    continuity, transfer = record.get('continuity'), metadata.get(CONTINUITY_PROVENANCE_KEY)
    if not isinstance(continuity, dict) or not isinstance(transfer, dict):
        return metadata
    del metadata[CONTINUITY_PROVENANCE_KEY]
    rest = {key: value for key, value in transfer.items() if key not in continuity or continuity[key] != value}
    return {**metadata, CONTINUITY_PROVENANCE_KEY: rest} if rest else metadata


def _stated_elsewhere(record: dict, view: dict, metadata: dict) -> set[str]:
    """The stored keys of an imported memory whose fact another field of this reply states."""
    stated = {key for field, key in _SHOWN_METADATA if field in view}
    if record.get('time_basis') == 'source_written':
        stated.add(SOURCE_WRITTEN_AT_KEY)
    if metadata.get(PROVENANCE_KEY) == f"{record.get('origin')}:{record.get('origin_subtype')}":
        stated.add(PROVENANCE_KEY)
    return stated


def _passage_view(payload: dict, include: frozenset[str], extras: InspectionExtras, body: bool) -> dict:
    occurrence = payload['occurrence']
    view = _non_null(occurrence, ('id', 'content') if body else ('id',))
    view.update(recorded_at=occurrence['recorded_at'], time_basis=occurrence['time_basis'], **_workspace(extras))
    view.update(_non_null(occurrence, ('source_path', 'section_path', 'source_document')))
    if occurrence.get('corpus_date') is not None:
        view.update(_non_null(occurrence, ('corpus_date', 'corpus_date_basis')))
    # When the index first saw this revision of the source; its other index
    # time restarts with every rebuild, so it dates nothing and is left out.
    if occurrence.get('updated_at') is not None:
        view['revision_first_seen_at'] = occurrence['updated_at']
    detail = {key: occurrence[key] for key in (
        'origin', 'origin_subtype', 'governance', 'corpus_state', 'title', 'source') if key in occurrence}
    if 'workspace_id' in occurrence:
        detail['workspace'] = extras.workspace
    if 'workspace_root' in occurrence:
        detail['workspace_root'] = occurrence['workspace_root']
    context = payload.get('context') or {}
    select_details(PASSAGE_DETAIL, view, {
        'context': context, 'hashes': occurrence.get('identities'),
        'occurrence': detail,
    }, include, availability={'context': bool(context.get('siblings'))})
    return view


def _continuation(page: dict) -> dict:
    return {'continuation': page['continuation']} if page.get('continuation') else {}


def _document_view(payload: dict, extras: InspectionExtras, body: bool) -> dict:
    """One page of an indexed file or heading."""
    shown = ('id', 'source_path', 'section_path', 'source_document', 'content', 'offset_chars', 'original_chars',
             'shortened', 'recorded_at', 'time_basis')
    if not body:
        shown = tuple(name for name in shown if name not in ('content', 'offset_chars', 'shortened'))
    return {**_non_null(payload['document'], shown), **_workspace(extras), **_continuation(payload)}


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
        shown = {'of': page['of'], 'items': page['items'], **_continuation(page)}, (('of', 'recorded_at'),)
        schema = LinkInspectionView
    elif payload.get('lane') == 'correction':
        shown = deepcopy(payload['correction']), (('at',), ('undone_at',), ('notes_left', '*', 'items', '[]', 'at'))
        schema = CorrectionInspectionView
    elif 'document' in payload:
        shown, schema = (_document_view(payload, extras, body), (('recorded_at',),)), DocumentPageView
    elif 'record' in payload:
        shown = _memory_view(payload, include, extras, calendar, body), _SHOWN_TIMES
        schema = MemoryInspectionView
    else:
        shown, schema = (_passage_view(payload, include, extras, body), _SHOWN_TIMES), PassageInspectionView
    return _result(packet, shown_times(*shown, calendar), schema)


def _exact_metadata(packet: dict) -> dict:
    return {field: packet[field] for field in ('files_checked_at', 'checks_published_at')
            if packet.get(field) is not None}


def stats_view(packet: dict, *, include: frozenset[str], workspace_names: Mapping[str, str]) -> dict:
    from daecore.server.scoping import workspace_name

    if not packet['ok']:
        return deepcopy(packet)
    view = {key: packet[key] for key in ('totals', 'measure', 'groups', 'cursor', 'next') if key in packet}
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


def _browse_text(item: dict) -> dict:
    """The preview of a listed item's text."""
    if 'content' not in item:
        return {}
    return {'content': item['content'], **({'shortened': True} if item.get('shortened') else {})}


def _browse_state(item: dict) -> dict:
    """That a listed memory is no longer current, since when and what replaced it."""
    if item.get('current') is not False:
        return {}
    return {'current': False, **_non_null(item, ('invalid_at', 'replaced_by'))}


def _browse_row(item: dict, *, order: str | None, previews: bool) -> dict:
    """One listed memory, passage or document. A listed link already holds only what it shows."""
    if 'from' in item:
        return deepcopy(item)
    shown = _present(item, ('id', 'memory_revision', 'recorded_at', 'time_basis', *MemoryDecisionFacts.__annotations__))
    if item.get('origin_workspace_ids'):
        shown['origin_workspace_ids'] = item['origin_workspace_ids']
    # An instant is the default precision; a date known only to the day says so.
    if item.get('time_precision') == 'day':
        shown['time_precision'] = 'day'
    if previews:
        shown.update(_browse_text(item))
    shown.update(deepcopy(_present(item, ('annotations',))))
    shown.update(_non_null(item, ('source_path', 'section_path', 'source_provider', 'named_file', 'named_file_match',
                                  'matched_note')))
    # The rendering names a workspace, or leaves it out for the reply's own.
    shown.update(_present(item, ('workspace_id',)))
    shown.update(_browse_state(item))
    # The number the list is ordered by.
    shown.update(_present(item, (order,)))
    if item['id'].startswith('mem_'):
        shown.update(_creator(item))
    return shown


def _browse_facts(item: dict, include: frozenset[str]) -> dict:
    """A listed memory's citation count and, when asked for, its recall returns."""
    fact = _present(item, ('citations',))
    if 'record_facts' in include:
        fact.update(_present(item, RecallReturnFacts.__annotations__))
    return {'id': item['id'], **fact} if fact else {}


def _adds_text(bodies, items: list[dict]) -> bool:
    """Whether any whole body holds more than its item's preview shows."""
    previews = {item['id']: item.get('content') for item in reversed(items) if 'id' in item}
    return any(body['content'] != previews.get(body['id']) for body in bodies)


def browse_view(packet: dict, *, include: frozenset[str]) -> dict:
    if not packet['ok']:
        return deepcopy(packet)
    order = packet.get('order')
    # Whole bodies make the preview of each one redundant.
    items = [_browse_row(item, order=order if order in NUMBERS else None, previews='full_text' not in include)
             for item in packet['items']]
    facts = [fact for item in packet['items'] if 'from' not in item and (fact := _browse_facts(item, include))]
    view = {'items': items, 'count': packet['count'], **_non_null(packet, ('cursor',)), **_exact_metadata(packet)}
    # Each listed item's numbers for every link condition, in the conditions' order.
    counts = [{'id': item['id'], **item['link_counts']} for item in packet['items'] if 'link_counts' in item]
    # Totals exist only when asked for, so they never count as more to ask for.
    select_details(BROWSE_DETAIL, view, {'record_facts': facts, 'link_counts': counts,
                                         'full_text': packet.get('full_text'), 'totals': packet.get('totals')},
                   include, availability={'link_counts': bool(counts),
                                          'full_text': _adds_text(packet.get('full_text', ()), items)})
    return _result(packet, view, BrowseView)
