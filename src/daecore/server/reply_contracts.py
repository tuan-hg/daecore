"""The declared shape of each reply, and the choice of its optional details, which never reads storage."""
from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby, zip_longest
from typing import Any, Literal, NotRequired, TypedDict, get_args

from daecore.evidence_dates import ContentDate
from daecore.memory.canonical.recall_returns import RecallReturnCounts, RecallReturnFacts
from daecore.memory.code_references.support import NamesDetails
from daecore.memory.read_facts import MemoryDecisionFacts
from daecore.memory.records.annotations import NoteDisclosure
from daecore.read_vocabulary import FileNameMatch
from daecore.server.next_calls import NextCall
from daecore.server.packet_contracts import LinkRowItem, UndoBlockerView

ENVELOPE_FIELDS = ('tool', 'ok', 'outcome', 'duration_ms', 'code', 'error', 'retryable', 'notices')
# Packet fields no reply shows: recall states `metadata_omitted` as a notice instead.
INTERNAL_FIELDS = ('tool', 'ok', 'metadata_omitted')
# A failed reply keeps next-action facts, never an empty successful result.
FAILURE_DETAIL_FIELDS = ('notices', 'notes', 'references', 'retirement', 'citations_refused', 'blockers', 'blockers_total',
                         'next', 'evidence_policy')
# Stored-text lanes receive the evidence boundary and public workspace names.
EVIDENCE_FIELDS = {'recall': ('items',), 'recent_context': ('items',), 'browse': ('items',),
                   'explore_link': ('items',), 'remember': ('neighbors',)}  # internal names
# Lists that a read leaves out when empty; its main list stays even then. For writes
# the operation registry decides, also for the saved outcomes of older calls.
EMPTY_READ_LISTS = {tool: ('notices',) for tool in ('recall', 'recent_context', 'explore_link', 'browse')}
# Retained data, including arbitrary user metadata. Its keys and values stay
# exact even when they reuse a navigation field's name or a renamed key.
RETAINED_FIELDS = frozenset({'metadata', 'provenance', 'target_binding', 'revision_identity'})
# Replies name memory concepts, not storage internals. Packets, saved retry results and the
# memory layer keep the internal names; rendering and the generated schemas apply these tables once.
PUBLIC_FIELD_NAMES = {
    'neighbors': 'related_memories', 'closeness': 'similarity', 'outgoing': 'outgoing_links',
    'continuation': 'cursor', 'invalid_at': 'retired_at', 'by': 'action_by',
    'selection': 'relevance', 'of': 'root',
    'file': 'source_path', 'heading': 'section_path',
}
# Who produced a record depends on how it arrived; an unknown origin keeps the
# internal name, which no published schema accepts.
PUBLIC_ORIGIN_DETAIL = {'authored': 'client', 'imported': 'source_provider',
                        'declared': 'discovered_by', 'discovered': 'discovered_by'}
# Server-built top-level sections that share a retained field's name; only the
# stored data nested inside them stays exact.
_BUILT_SECTIONS = {'inspect': frozenset({'provenance'})}
# Internal flags that a reply states as one `state`.
_STATE_FLAGS = ('current', 'retired')
# A suggested call's arguments are written as its tool takes them: browse's order `by` stays `by`.
_EXACT_FIELDS = RETAINED_FIELDS | {'arguments'}


def public_names(value, tool: str | None = None):
    """Rename internal keys in a server-built reply to their public names."""
    if isinstance(value, dict):
        return _public_fields(value, _EXACT_FIELDS - _BUILT_SECTIONS.get(tool, frozenset()))
    return _public_value(value)


def _public_value(value):
    if isinstance(value, dict):
        return _public_fields(value)
    return [_public_value(item) for item in value] if isinstance(value, list) else value


def _public_fields(node, exact=_EXACT_FIELDS):
    """The fields of ``node`` by public name. What a field in ``exact`` holds stays as it is."""
    renamed = {}
    for key, item in node.items():
        if key in _STATE_FLAGS and type(item) is bool:
            renamed['state'] = 'current' if item == (key == 'current') else 'retired'
            continue
        name = PUBLIC_FIELD_NAMES.get(key, key)
        if key == 'origin_subtype':
            name = PUBLIC_ORIGIN_DETAIL.get(node.get('origin'), key)
        renamed[name] = item if name in exact else _public_value(item)
    return renamed


def public_schema_names(schema: dict) -> dict:
    """Apply :func:`public_names` to a generated result schema, in place.

    An origin detail depends on the record's origin, so it becomes one optional field per public name.
    Inspect's provenance section is an open object here, so it has no property names to rename."""
    _rename_schemas(schema)
    return schema


def _rename_schemas(node):
    parts = node if isinstance(node, list) else ()
    if isinstance(node, dict):
        _rename_object(node)
        parts = _inner_schemas(node)
    for part in parts:
        _rename_schemas(part)


def _rename_object(node):
    properties = node.get('properties')
    if not isinstance(properties, dict):
        return
    renamed = {}
    for key, item in properties.items():
        if _is_state_flag(key, properties):
            renamed['state'] = {'type': 'string', 'enum': ['current', 'retired']}
        elif key == 'origin_subtype':
            renamed.update(dict.fromkeys(PUBLIC_ORIGIN_DETAIL.values(), item))
        else:
            renamed[PUBLIC_FIELD_NAMES.get(key, key)] = item
    node['properties'] = renamed
    if 'required' in node:
        node['required'] = ['state' if _is_state_flag(key, properties) else PUBLIC_FIELD_NAMES.get(key, key)
                            for key in node['required'] if key != 'origin_subtype']


def _is_state_flag(key, properties) -> bool:
    return key in _STATE_FLAGS and properties[key].get('type') == 'boolean'


def _inner_schemas(node):
    """The schemas inside ``node``, without its literal values and the fields that hold retained data."""
    for key, item in node.items():
        if key == 'properties' and isinstance(item, dict):
            yield from (child for name, child in item.items() if name not in RETAINED_FIELDS)
        elif key not in {'const', 'enum', 'default', 'examples'}:
            yield item


MemorySection = Literal['events', 'delivered_queries', 'lineage', 'hashes', 'bodies', 'provenance', 'code_references']
PassageSection = Literal['context', 'hashes', 'occurrence']
BrowseSection = Literal['record_facts', 'link_counts', 'full_text', 'totals']
StatsSection = Literal['attribution', 'citations', 'links', 'snapshot']
InspectSection = Literal[tuple(dict.fromkeys((*get_args(MemorySection), *get_args(PassageSection))))]


@dataclass(frozen=True)
class DetailPolicy:
    sections: tuple[str, ...]


MEMORY_DETAIL = DetailPolicy(get_args(MemorySection))
PASSAGE_DETAIL = DetailPolicy(get_args(PassageSection))
BROWSE_DETAIL = DetailPolicy(get_args(BrowseSection))
STATS_DETAIL = DetailPolicy(get_args(StatsSection))


def origin_detail(names, *, full: bool = False) -> dict:
    """Keep attribution visible without letting one long list consume a page."""
    if not names:
        return {}
    names = list(names)
    if full or len(names) <= 4:
        return {'origin_workspaces': names}
    return {'origin_workspaces': names[:4], 'origin_workspaces_total': len(names)}


class IncludeError(ValueError):
    """The requested detail is outside this tool or reference lane."""


def detail_policy(tool: str, reference: str | None = None) -> DetailPolicy | None:
    if tool == 'inspect':
        if isinstance(reference, str) and reference.startswith(('mem_', 'imp_')):
            return MEMORY_DETAIL
        if isinstance(reference, str) and reference.startswith('corp_'):
            return PASSAGE_DETAIL
        return None
    return {'fetch_stats': STATS_DETAIL, 'browse': BROWSE_DETAIL}.get(tool)


def include_sections(tool: str, reference: str | None = None) -> tuple[str, ...]:
    """The sections a contract accepts."""
    policy = detail_policy(tool, reference)
    return policy.sections if policy is not None else ()


def validate_include(tool: str, include, reference: str | None = None, *, key: str = 'include') -> frozenset[str]:
    """The requested optional parts of a reply; ``key`` is the name the caller wrote them under."""
    allowed = include_sections(tool, reference)
    if include is None:
        return frozenset()
    if not _distinct_names(include) or not set(include) <= set(allowed):
        lane = f' ({reference.split("_", 1)[0]} reference)' if tool == 'inspect' and isinstance(reference, str) else ''
        raise IncludeError(f'{tool}{lane} {key} must be a list of distinct section names; '
                           f'accepted: {", ".join(allowed) or "none for this reference"}')
    return frozenset(include)


def _distinct_names(value) -> bool:
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        return False
    return len(set(value)) == len(value)


def select_details(policy: DetailPolicy, view: dict, sections: dict, include: frozenset[str],
                   *, availability: dict[str, bool] | None = None) -> None:
    """Requested detail and remaining availability; totals belong with their lists."""
    for name, value in sections.items():
        if name in include and value is not None:
            view[name] = value
    available = [name for name in policy.sections if name not in include
                 and (availability or {}).get(name, bool(sections.get(name)))]
    if available:
        view['more'] = available


@dataclass(frozen=True)
class DetailUnit:
    priority: int
    item: str
    apply: Callable[[dict], None]
    round: int = 0


def admit_details(required: dict, units: Sequence[DetailUnit], *, fits: Callable[[dict], bool],
                  in_order: Collection[int] = ()) -> dict:
    """Try whole units in stable rounds without displacing any required evidence.

    A unit that does not fit ends its item's units in that priority, so a later one never looks as though
    nothing preceded it. In a priority named in ``in_order`` it ends the priority, so no later item gains
    what an earlier one was refused.
    """
    selected = required
    if not units or not fits(required):
        return selected
    for priority, turns in groupby(_in_turns(units), key=lambda unit: unit.priority):
        selected = _admit_priority(selected, turns, fits, strict=priority in in_order)
    return selected


def _admit_priority(selected: dict, turns: Iterable[DetailUnit], fits: Callable[[dict], bool], *, strict: bool) -> dict:
    refused = set()
    for unit in turns:
        if unit.item in refused:
            continue
        candidate = deepcopy(selected)
        unit.apply(candidate)
        if fits(candidate):
            selected = candidate
        elif strict:
            break
        else:
            refused.add(unit.item)
    return selected


def _in_turns(units: Sequence[DetailUnit]) -> Iterator[DetailUnit]:
    """Units by priority and round; within a round, every item gives one unit before any gives its next."""
    rounds: dict[tuple[int, int], dict[str, list[DetailUnit]]] = {}
    for unit in units:
        rounds.setdefault((unit.priority, unit.round), {}).setdefault(unit.item, []).append(unit)
    for key in sorted(rounds):
        for turn in zip_longest(*rounds[key].values()):
            yield from (unit for unit in turn if unit is not None)


def baseline_notes_fit(body: dict) -> bool:
    """Recall's note preview: at most two notes and 512 characters for each memory.

    The reply's evidence budget, not a limit of its own, bounds how many previews a reply keeps. More
    notes join a reply with spare room through the same admission: this is a floor, not a ceiling.
    """
    blocks = [item['annotations'].get('items') or [] for item in body.get('items', ()) if item.get('annotations')]
    return all(len(notes) <= 2 and sum(len(note['content']) for note in notes) <= 512 for notes in blocks)


@lru_cache(maxsize=32)
def _validator(schema):
    from pydantic import TypeAdapter

    return TypeAdapter(schema)


def validate_result(value: dict, schema, *, label: str) -> dict:
    """Reject unknown typed fields without rewriting opaque user data."""
    checked = _validator(schema).validate_python(value, strict=True)
    if checked != value:
        raise ValueError(f'{label} contains fields outside its declared contract')
    return checked


def result_schema(schema) -> dict:
    """Generate the closed schema of a validated packet or view type.

    An internal packet and its rendered view are distinct types. This does not advertise another MCP result channel.
    """
    from pydantic.json_schema import GenerateJsonSchema

    class ClosedResultSchema(GenerateJsonSchema):
        def typed_dict_schema(self, schema):
            result = super().typed_dict_schema(schema)
            result['additionalProperties'] = False
            return result

    return _validator(schema).json_schema(schema_generator=ClosedResultSchema)


class _EvidenceView(TypedDict):
    id: str
    # Left out on request, and on a memory's later pages.
    content: NotRequired[str]
    recorded_at: str | None
    time_basis: str


class ImportedPiece(TypedDict):
    """Where an imported memory sits among the pieces its file was cut into.

    A neighbour is named only when the store can tell exactly which piece of
    the same version of the file it is.
    """

    number: int
    count: int
    previous_id: NotRequired[str]
    next_id: NotRequired[str]


class MemoryInspectionView(_EvidenceView, MemoryDecisionFacts, RecallReturnFacts, total=False):
    next: list[NextCall]
    code_references: NamesDetails
    memory_revision: str
    memory_revisions: dict[str, str]
    retirement: dict[str, Any]
    adoption: dict[str, Any]
    created_by: dict[str, str]
    source_provider: str
    # An imported memory's file within its source and its heading path, and
    # its place among the file's pieces when there are several.
    source_path: str
    section_path: str
    piece: ImportedPiece
    workspace: str
    created_at: str
    first_recorded_at: str
    updated_at: str
    invalid_at: str
    origin_workspaces: list[str]
    origin_workspaces_total: int
    linked_memory_ids: list[str]
    citations: list[dict[str, Any]]
    # The files the code reference check tracks for the text, as its last pass stored them: at most 32.
    watched_files: list[str]
    notes: list[dict[str, Any]]
    events: dict[str, Any]
    delivered_queries: dict[str, Any]
    lineage: dict[str, Any]
    hashes: dict[str, Any]
    bodies: dict[str, str]
    body_dates: dict[str, ContentDate]
    continuation: str
    provenance: dict[str, Any]
    more: list[str]


class PassageExcerpt(TypedDict):
    content: str
    shortened: NotRequired[bool]
    original_chars: NotRequired[int]


class NearbyPassage(PassageExcerpt):
    id: str
    section_path: NotRequired[str | None]
    recorded_at: NotRequired[str | None]
    time_basis: NotRequired[str]


class PassageContext(TypedDict, total=False):
    siblings: list[NearbyPassage]
    section: PassageExcerpt
    section_path: str | None
    unavailable: Literal[True]


class OmissionNote(TypedDict):
    reason: str
    measure: str
    extent: int | None
    location: NotRequired[dict[str, str | int]]


NativeSource = TypedDict('NativeSource', {
    'format': str, 'class': str, 'provider': dict[str, str | None], 'contract': int,
    'level': str, 'policy_revision': int, 'input_sha256': str,
    'locations': list[dict[str, str | int]], 'omissions': list[str], 'omission_notes': list[OmissionNote],
}, total=False)


class PassageInspectionView(_EvidenceView, total=False):
    workspace: str
    source_path: str
    section_path: str
    source_document: NativeSource
    corpus_date: str
    corpus_date_basis: str
    revision_first_seen_at: str
    context: PassageContext
    hashes: dict[str, Any]
    occurrence: dict[str, Any]
    more: list[str]


class DocumentInspectionView(TypedDict):
    id: str
    recorded_at: str
    time_basis: str
    source_path: str
    section_path: str
    # A page without its text, on request, has none of these three.
    content: NotRequired[str]
    offset_chars: NotRequired[int]
    original_chars: int
    shortened: NotRequired[bool]


class LinkInspectionView(TypedDict):
    """The links around one item: its root, one page of links and, while more remain, the cursor."""

    of: dict[str, Any]
    items: list[dict[str, Any]]
    continuation: NotRequired[str]


class CorrectionReplacement(TypedDict):
    id: str
    disposition: Literal['created', 'reused', 'reopened']
    state: Literal['current', 'pending', 'retired']


class CorrectionUndo(TypedDict):
    # `unchecked`: nothing read blocks the undo, but the evidence on what relies on the replacement could
    # not be read now; `note` says why.
    state: Literal['possible', 'blocked', 'unchecked']
    blockers: NotRequired[list[UndoBlockerView]]
    blockers_total: NotRequired[int]
    note: NotRequired[str]


class CorrectionInspectionView(TypedDict):
    """One correction: what it did, to which memories, and whether it can be undone now."""

    correction_id: str
    operation: Literal['replace', 'retire', 'merge']
    # Absent only when an erasure left an undone correction nothing but its undo.
    at: NotRequired[str]
    # A surviving, visible participant can disclose the decision that involved it.
    reason: NotRequired[str]
    created_by: NotRequired[dict[str, str]]
    retired: list[dict[str, str]]
    retired_unavailable: NotRequired[int]
    forgotten_participants: NotRequired[int]
    replacement: NotRequired[CorrectionReplacement]
    # Every source the correction put on its replacement, carried over or named in the request.
    citations_added: NotRequired[list[str]]
    notes_left: NotRequired[dict[str, NoteDisclosure]]
    undone: NotRequired[Literal[True]]
    undone_at: NotRequired[str]
    undo: NotRequired[CorrectionUndo]


class DocumentPageView(DocumentInspectionView, total=False):
    workspace: str
    source_document: NativeSource
    continuation: str


class BrowseItemView(MemoryDecisionFacts, RecallReturnCounts, total=False):
    id: str
    memory_revision: str
    recorded_at: str | None
    time_basis: str
    time_precision: str
    content: str
    shortened: bool
    annotations: NoteDisclosure
    source_path: str
    section_path: str
    created_by: dict[str, str]
    source_provider: str
    workspace_id: str | None
    origin_workspace_ids: list[str]
    invalid_at: str
    replaced_by: str
    named_file: str
    named_file_match: FileNameMatch
    # The note whose words matched contains, when the memory's own text did not.
    matched_note: str
    # The number a list is ordered by, on each of its items.
    size: int
    lineage_members: int
    citations: int
    passages: int


class BrowseRecordFacts(RecallReturnFacts, total=False):
    id: str
    citations: int


class BrowseFullTextView(TypedDict, total=False):
    id: str
    content: str
    shortened: bool
    original_chars: int


class BrowseView(TypedDict, total=False):
    # Records, or with from links the links listed; a listed link already shows only its own fields.
    items: list[BrowseItemView | LinkRowItem]
    count: int
    cursor: str
    record_facts: list[BrowseRecordFacts]
    link_counts: list[dict[str, Any]]
    full_text: list[BrowseFullTextView]
    totals: dict[str, Any]
    more: list[str]
    next: list[NextCall]
    files_checked_at: str
    checks_published_at: str


class StatsView(TypedDict, total=False):
    cursor: str
    next: list[NextCall]
    totals: dict[str, Any]
    measure: dict[str, Any]
    groups: dict[str, Any]
    complete: bool
    reason: str
    attribution: dict[str, Any]
    citations: dict[str, Any]
    links: dict[str, Any]
    snapshot: dict[str, Any]
    more: list[str]
    files_checked_at: str
    checks_published_at: str
