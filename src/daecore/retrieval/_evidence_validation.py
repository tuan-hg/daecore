"""Validate individual retrieved evidence, provenance and exact inspection."""
from __future__ import annotations

import math
from typing import Any

from daecore.digests import is_sha256
from daecore.evidence_dates import MEMORY_TIME_BASES, TIME_BASES

from ._contract_primitives import (
    ITEM_KEYS,
    OTHER_FILES_SHOWN,
    PROVENANCE_KEYS,
    RetrievalContractError,
    closed_keys,
    exact_keys,
    integer,
    nullable_string,
    require_object,
)


def validate_memory_revision(value, *, field: str) -> None:
    from daecore.memory.records.revisions import MemoryRevisionError, require_revision_token

    try:
        require_revision_token(value)
    except MemoryRevisionError as exc:
        raise RetrievalContractError(f'{field} lacks its observed memory state token') from exc


def validate_pending(pending: tuple[dict, ...]) -> None:
    from daecore.evidence_identity import EvidenceKind, parse_canonical
    from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES

    if len(pending) > 1:
        raise RetrievalContractError('only one pending write may accompany recall')
    for item in pending:
        exact_keys(item, frozenset({'reference', 'excerpt', 'memory_revision', 'recorded_at', 'time_basis'}),
                   field='pending write')
        validate_memory_revision(item['memory_revision'], field='pending write')
        if not isinstance(item['recorded_at'], str) or item['time_basis'] not in MEMORY_TIME_BASES:
            raise RetrievalContractError('pending write requires its captured memory date')
        try:
            identity = parse_canonical(item['reference'])
        except ValueError as exc:
            raise RetrievalContractError('pending write requires an exact memory reference') from exc
        if (identity.kind not in (EvidenceKind.MEMORY, EvidenceKind.IMPORTED)
                or not isinstance(item['excerpt'], str) or len(item['excerpt']) > MAX_MEMORY_CONTENT_BYTES
                or len(item['excerpt'].encode('utf-8')) > MAX_MEMORY_CONTENT_BYTES):
            raise RetrievalContractError('pending write requires bounded memory evidence')


def validate_item(item: dict[str, Any]) -> None:
    """Check one evidence row in the contract's refusal order."""
    exact_keys(item, ITEM_KEYS, field='retrieval item', optional=frozenset({'also_in'}))
    _item_identity(item)
    _item_score(item)
    _item_content(item)
    _item_rank_metadata(item)
    _item_disclosure(item)
    _item_dates_and_origins(item)
    _item_provenance(item)
    if 'also_in' in item:
        _other_files(item)


def _other_files(item):
    other = item['also_in']
    exact_keys(other, frozenset({'count', 'files'}), field='also_in')
    count = integer(other['count'], field='other file count', minimum=1)
    files = other['files']
    if not isinstance(files, list) or len(files) != min(count, OTHER_FILES_SHOWN):
        raise RetrievalContractError('other files must show the bounded page of distinct locations')
    locations = set()
    for file in files:
        exact_keys(file, frozenset({'workspace_id', 'source_path'}), field='other file')
        if not all(isinstance(value, str) and value for value in file.values()):
            raise RetrievalContractError('other files require a workspace and path')
        locations.add((file['workspace_id'], file['source_path']))
    if len(locations) != len(files):
        raise RetrievalContractError('other files must be distinct')
    if item['kind'] == 'corpus':
        own = next((ref for ref in item['provenance'] if ref['id'] == item['reference']), {})
        if not own.get('workspace_id') or own.get('source_path') != item['source_path']:
            raise RetrievalContractError('other files require the displayed file in provenance')
        if (own['workspace_id'], item['source_path']) in locations:
            raise RetrievalContractError('other files must exclude the displayed file')


def _item_identity(item):
    reference = item.get('reference')
    if not isinstance(reference, str) or not reference:
        raise RetrievalContractError('retrieval item reference must be a non-empty string')
    kind = item.get('kind')
    if kind not in ('owned_memory', 'imported_memory', 'corpus'):
        raise RetrievalContractError('retrieval item kind is invalid')
    channel = item.get('channel')
    if channel not in ('memory', 'corpus'):
        raise RetrievalContractError('retrieval item channel is invalid')
    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind, parse_canonical

    try:
        parsed = parse_canonical(reference)
    except EvidenceIdentityError as exc:
        raise RetrievalContractError(
            f'retrieval item reference is not canonical: {exc}'
        ) from exc
    expected_kind = {
        'owned_memory': EvidenceKind.MEMORY,
        'imported_memory': EvidenceKind.IMPORTED,
        'corpus': EvidenceKind.CORPUS,
    }[kind]
    expected_channel = 'corpus' if expected_kind is EvidenceKind.CORPUS else 'memory'
    if parsed.kind is not expected_kind or channel != expected_channel:
        raise RetrievalContractError(
            'retrieval item reference, kind, and channel do not agree'
        )
    if channel == 'memory':
        validate_memory_revision(item.get('memory_revision'), field='retrieval memory item')
    elif item.get('memory_revision') is not None:
        raise RetrievalContractError('a corpus passage cannot have a memory state token')


def _item_score(item):
    integer(item.get('rank'), field='retrieval item rank', minimum=1)
    score = item.get('score')
    if score is not None and (
        isinstance(score, bool)
        or not isinstance(score, int | float)
        or not math.isfinite(float(score))
    ):
        raise RetrievalContractError(
            'retrieval item score must be a finite number or null'
        )


def _item_content(item):
    for field in (
        'score_kind', 'excerpt', 'source', 'source_path', 'section_path',
        'origin',
    ):
        nullable_string(item.get(field), field=f'retrieval item {field}')
    if not isinstance(item.get('excerpt'), str):
        raise RetrievalContractError('retrieval item excerpt must be a string')
    if not isinstance(item.get('annotations'), list):
        raise RetrievalContractError('retrieval item annotations must be an array')
    require_object(item.get('evidence'), field='retrieval item evidence')


def _item_rank_metadata(item):
    for field in ('fused_rank', 'hybrid_rank'):
        value = item.get(field)
        if value is not None:
            integer(value, field=f'retrieval item {field}')
    if not isinstance(item.get('pending_projection'), bool):
        raise RetrievalContractError('retrieval item pending_projection must be a boolean')
    if item['pending_projection']:
        raise RetrievalContractError('a pending write cannot occupy a ranked result slot')
    probability = item['usefulness_probability']
    if probability is not None and (
        type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1
    ):
        raise RetrievalContractError('usefulness probability must be within zero and one')


def _item_disclosure(item):
    if not isinstance(item['selection_confident'], bool) or not isinstance(item['truncated'], bool):
        raise RetrievalContractError('confidence and truncation must be booleans')
    original = integer(item['original_length'], field='original length')
    if len(item['excerpt']) > original or not item['truncated'] and len(item['excerpt']) != original:
        raise RetrievalContractError('excerpt length differs from its truncation disclosure')
    if item['search_text_id'] is not None and not is_sha256(item['search_text_id']):
        raise RetrievalContractError('search text identity must be a full digest')


def _item_dates_and_origins(item):
    nullable_string(item['created_at'], field='created_at')
    nullable_string(item['recorded_at'], field='recorded_at')
    if item['time_basis'] is not None and item['time_basis'] not in TIME_BASES:
        raise RetrievalContractError('retrieval time basis must identify its stored date source')
    # Which origins a memory lists is its read's rule: several, or the one that saved the text again when the
    # memory itself has no workspace. The contract checks only their shape.
    origins = item['origin_workspace_ids']
    if origins is not None and (
        not isinstance(origins, list) or not origins or len(set(origins)) != len(origins)
        or not all(isinstance(origin, str) and origin for origin in origins)
    ):
        raise RetrievalContractError('origin workspaces must be distinct ids, or null')


def _item_provenance(item):
    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind, parse_canonical

    provenance = item['provenance']
    if not isinstance(provenance, list) or len(provenance) > 8:
        raise RetrievalContractError('provenance must be a bounded reference page')
    seen = set()
    for reference in provenance:
        closed_keys(reference, PROVENANCE_KEYS, field='provenance')
        try:
            identity = parse_canonical(reference.get('id'))
        except EvidenceIdentityError as exc:
            raise RetrievalContractError('provenance requires canonical occurrence references') from exc
        if identity.text in seen:
            raise RetrievalContractError('provenance references must not repeat')
        seen.add(identity.text)
        if reference.get('memory_id') != (None if identity.kind is EvidenceKind.CORPUS else identity.text):
            raise RetrievalContractError('provenance reference and memory identity do not agree')
        for name, value in reference.items():
            nullable_string(value, field=f'provenance {name}')
    if integer(item['provenance_count'], field='provenance count', minimum=1) < len(provenance):
        raise RetrievalContractError('provenance count cannot be smaller than its page')


def validate_inspection(inspection: dict[str, Any]) -> None:
    """Validate the inspection at the wire boundary.

    The inspection's producer owns its fields, so retrieval does not copy
    every one. It does require the identity and lane discriminators needed
    to render the response safely and refuses a success-shaped empty object.
    """
    if inspection.get('kind') != 'evidence_inspection':
        raise RetrievalContractError("inspection kind must be 'evidence_inspection'")
    lane = _inspection_lane(inspection)
    _inspection_payload(inspection, lane)


def _inspection_lane(inspection):
    identity = inspection.get('id')
    if not isinstance(identity, str) or not identity:
        raise RetrievalContractError('inspection id must be a non-empty string')
    from daecore.evidence_identity import (
        EvidenceIdentityError,
        EvidenceKind,
        parse_canonical,
    )

    try:
        parsed = parse_canonical(identity)
    except EvidenceIdentityError as exc:
        raise RetrievalContractError(
            f'inspection id is not canonical: {exc}'
        ) from exc
    lane = inspection.get('lane')
    if lane not in ('owned_memory', 'mirrored_memory', 'source_projection', 'source_document'):
        raise RetrievalContractError('inspection lane is invalid')
    expected_lane = {
        EvidenceKind.MEMORY: 'owned_memory',
        EvidenceKind.IMPORTED: 'mirrored_memory',
        EvidenceKind.CORPUS: 'source_projection',
        EvidenceKind.DOCUMENT: 'source_document',
    }.get(parsed.kind)
    if lane != expected_lane:
        raise RetrievalContractError(
            'inspection reference kind and lane do not agree'
        )
    return lane


def _inspection_payload(inspection, lane):
    if lane == 'source_document':
        if not isinstance(inspection.get('document'), dict) or not isinstance(inspection['document'].get('content'), str):
            raise RetrievalContractError('inspection document must carry indexed text')
    elif lane == 'source_projection':
        for field in ('occurrence', 'context'):
            require_object(inspection.get(field), field=f'inspection {field}')
    else:
        require_object(inspection.get('record'), field='inspection record')
        validate_memory_revision(inspection['record'].get('memory_revision'), field='inspection record')
        require_object(inspection.get('events'), field='inspection events')
