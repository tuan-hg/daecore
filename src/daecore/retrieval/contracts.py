"""Typed daemon boundary for relevance search and exact inspection.

The CLI and the daemon exchange one small, closed JSON contract.  The wire
shape deliberately carries the request working directory because corpus scope
is request-local; it never borrows the daemon's process directory.  Public MCP
tools do not use this wire transport, but their recall implementation consumes
the same :class:`RetrievalRequest` inside the daemon.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

RETRIEVAL_REQUEST_SCHEMA_VERSION = 4
RETRIEVAL_RESPONSE_SCHEMA_VERSION = 8

RetrievalMode = Literal['search', 'inspect']

_REQUEST_KEYS = frozenset({
    'schema_version',
    'mode',
    'query',
    'reference',
    'workspaces',
    'focus',
    'id_prefix',
    'cwd',
    'include_bodies',
    'cursor',
    'recorded_from',
    'recorded_to',
})
_RESPONSE_KEYS = frozenset({
    'schema_version',
    'ok',
    'mode',
    'request',
    'items',
    'ranking',
    'selection',
    'pending',
    'channels',
    'notices',
    'inspection',
    'error',
    'code',
    'retryable',
})
_ITEM_KEYS = frozenset({
    'memory_revision',
    'reference', 'kind', 'channel', 'rank', 'score', 'score_kind', 'excerpt',
    'source', 'source_path', 'section_path', 'origin', 'lifecycle',
    'annotations', 'evidence', 'fused_rank', 'hybrid_rank',
    'pending_projection', 'usefulness_probability', 'selection_confident',
    'search_text_id', 'provenance', 'provenance_count', 'original_length',
    'truncated', 'created_at', 'origin_workspace_ids', 'recorded_at', 'time_basis',
})
_RANKING_KEYS = frozenset({
    'pipeline', 'fusion', 'embedder', 'reranker', 'reranker_state',
    'generation', 'index_signature', 'memory_pipeline', 'identity',
})
_CHANNEL_KEYS = frozenset({'corpus', 'memory'})
_CHANNEL_STATE_KEYS = frozenset({'attempted', 'delivered', 'degraded', 'reason'})
_NOTICE_KEYS = frozenset({'code', 'message', 'count', 'requested', 'served', 'reason'})
_PROVENANCE_KEYS = frozenset({
    'id', 'memory_id', 'workspace_id', 'source', 'source_path', 'section_path',
    'qrel_target_id', 'atom_identity', 'content_revision_id',
    'revision_occurrence_id', 'correction_revision_identity',
})


class RetrievalContractError(ValueError):
    """The caller supplied or received a retrieval shape this runtime rejects."""


def _closed_keys(value: dict[str, Any], allowed: frozenset[str], *, field: str) -> None:
    if not isinstance(value, dict):
        raise RetrievalContractError(f'{field} must be an object')
    unknown = set(value).difference(allowed)
    if unknown:
        raise RetrievalContractError(
            f"unknown {field} field(s): " + ', '.join(sorted(map(str, unknown)))
        )


def _exact_keys(value: dict[str, Any], expected: frozenset[str], *, field: str) -> None:
    _closed_keys(value, expected, field=field)
    missing = expected.difference(value)
    if missing:
        raise RetrievalContractError(
            f"missing {field} field(s): " + ', '.join(sorted(missing))
        )


def _integer(value: object, *, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RetrievalContractError(f'{field} must be an integer >= {minimum}')
    return value


def _sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _validate_selection(selection: object, items: tuple[dict, ...]) -> None:
    from daecore.retrieval.prefix_selection import SELECTOR_POLICY

    if not isinstance(selection, dict):
        raise RetrievalContractError('a search requires selection metadata')
    _exact_keys(selection, frozenset({
        'policy', 'status', 'depth', 'calibration_id', 'estimated_precision',
    }), field='selection')
    status = selection['status']
    if selection['policy'] != SELECTOR_POLICY or status not in (
        'confident', 'low_confidence_best_available', 'ranking_degraded', 'reranker_not_configured',
        'calibration_unavailable', 'calibration_rejected', 'ranking_invalid', 'no_candidates',
    ):
        raise RetrievalContractError('selection policy or status is invalid')
    if status == 'no_candidates' and items:
        raise RetrievalContractError('no_candidates cannot carry evidence')
    if _integer(selection['depth'], field='selection depth') != len(items):
        raise RetrievalContractError('selection depth differs from the returned prefix')
    confident = status == 'confident'
    calibrated = confident or status == 'low_confidence_best_available'
    flags = [item['selection_confident'] for item in items]
    if bool(any(flags)) != confident or flags != sorted(flags, reverse=True):
        raise RetrievalContractError('item confidence differs from the selection status')
    if calibrated:
        precision = selection['estimated_precision']
        if (not _sha256(selection['calibration_id']) or type(precision) not in (int, float)
                or not math.isfinite(precision) or not 0 <= precision <= 1 or not items):
            raise RetrievalContractError('calibrated selection requires its mapping and estimated precision')
        if any(item['usefulness_probability'] is None for item in items):
            raise RetrievalContractError('calibrated items require usefulness probabilities')
        expected = math.fsum(item['usefulness_probability'] for item in items) / len(items)
        if not math.isclose(precision, expected, rel_tol=0, abs_tol=1e-12):
            raise RetrievalContractError('selection precision differs from its returned probabilities')
        probabilities = [item['usefulness_probability'] for item in items]
        if probabilities != sorted(probabilities, reverse=True):
            raise RetrievalContractError('selection probabilities differ from the ranked order')
    elif selection['calibration_id'] is not None or selection['estimated_precision'] is not None or any(
        item['usefulness_probability'] is not None for item in items
    ):
        raise RetrievalContractError('uncalibrated selection cannot claim calibrated scores')
    # The transport bounds the candidate envelope; tuning and fallback decisions
    # belong to the producer and do not silently change this wire schema.
    if len(items) > 50:
        raise RetrievalContractError('selection exceeds the candidate envelope')


def _validate_memory_revision(value, *, field: str) -> None:
    from daecore.memory.records.revisions import MemoryRevisionError, require_revision_token

    try:
        require_revision_token(value)
    except MemoryRevisionError as exc:
        raise RetrievalContractError(f'{field} lacks its observed memory state token') from exc


def _validate_pending(pending: tuple[dict, ...]) -> None:
    from daecore.evidence_identity import EvidenceKind, parse_canonical
    from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES

    if len(pending) > 1:
        raise RetrievalContractError('only one pending write may accompany recall')
    for item in pending:
        _exact_keys(item, frozenset({'reference', 'excerpt', 'memory_revision'}), field='pending write')
        _validate_memory_revision(item['memory_revision'], field='pending write')
        try:
            identity = parse_canonical(item['reference'])
        except ValueError as exc:
            raise RetrievalContractError('pending write requires an exact memory reference') from exc
        if (identity.kind not in (EvidenceKind.MEMORY, EvidenceKind.IMPORTED)
                or not isinstance(item['excerpt'], str) or len(item['excerpt']) > MAX_MEMORY_CONTENT_BYTES
                or len(item['excerpt'].encode('utf-8')) > MAX_MEMORY_CONTENT_BYTES):
            raise RetrievalContractError('pending write requires bounded memory evidence')


def _validate_item(item: dict[str, Any]) -> None:
    _exact_keys(item, _ITEM_KEYS, field='retrieval item')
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
        _validate_memory_revision(item.get('memory_revision'), field='retrieval memory item')
    elif item.get('memory_revision') is not None:
        raise RetrievalContractError('a corpus passage cannot have a memory state token')
    _integer(item.get('rank'), field='retrieval item rank', minimum=1)
    score = item.get('score')
    if score is not None and (
        isinstance(score, bool)
        or not isinstance(score, int | float)
        or not math.isfinite(float(score))
    ):
        raise RetrievalContractError(
            'retrieval item score must be a finite number or null'
        )
    for field in (
        'score_kind', 'excerpt', 'source', 'source_path', 'section_path',
        'origin',
    ):
        value = item.get(field)
        if value is not None and not isinstance(value, str):
            raise RetrievalContractError(f'retrieval item {field} must be a string or null')
    if not isinstance(item.get('excerpt'), str):
        raise RetrievalContractError('retrieval item excerpt must be a string')
    if item.get('lifecycle') is not None and not isinstance(item.get('lifecycle'), dict):
        raise RetrievalContractError('retrieval item lifecycle must be an object or null')
    if not isinstance(item.get('annotations'), list):
        raise RetrievalContractError('retrieval item annotations must be an array')
    if not isinstance(item.get('evidence'), dict):
        raise RetrievalContractError('retrieval item evidence must be an object')
    for field in ('fused_rank', 'hybrid_rank'):
        value = item.get(field)
        if value is not None:
            _integer(value, field=f'retrieval item {field}')
    if not isinstance(item.get('pending_projection'), bool):
        raise RetrievalContractError('retrieval item pending_projection must be a boolean')
    if item['pending_projection']:
        raise RetrievalContractError('a pending write cannot occupy a ranked result slot')
    probability = item['usefulness_probability']
    if probability is not None and (
        type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1
    ):
        raise RetrievalContractError('usefulness probability must be within zero and one')
    if not isinstance(item['selection_confident'], bool) or not isinstance(item['truncated'], bool):
        raise RetrievalContractError('confidence and truncation must be booleans')
    original = _integer(item['original_length'], field='original length')
    if len(item['excerpt']) > original or not item['truncated'] and len(item['excerpt']) != original:
        raise RetrievalContractError('excerpt length differs from its truncation disclosure')
    if item['search_text_id'] is not None and not _sha256(item['search_text_id']):
        raise RetrievalContractError('search text identity must be a full digest')
    if item['created_at'] is not None and not isinstance(item['created_at'], str):
        raise RetrievalContractError('created_at must be a string or null')
    if item['recorded_at'] is not None and not isinstance(item['recorded_at'], str):
        raise RetrievalContractError('recorded_at must be a string or null')
    if item['time_basis'] not in (None, 'recorded', 'source_written'):
        raise RetrievalContractError('memory time basis must be recorded, source_written or null')
    origins = item['origin_workspace_ids']
    if origins is not None and (
        not isinstance(origins, list) or len(origins) < 2 or len(set(origins)) != len(origins)
        or not all(isinstance(origin, str) and origin for origin in origins)
    ):
        raise RetrievalContractError('origin workspaces must be two or more distinct ids, or null')
    provenance = item['provenance']
    if not isinstance(provenance, list) or len(provenance) > 8:
        raise RetrievalContractError('provenance must be a bounded reference page')
    seen = set()
    for reference in provenance:
        _closed_keys(reference, _PROVENANCE_KEYS, field='provenance')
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
            if value is not None and not isinstance(value, str):
                raise RetrievalContractError(f'provenance {name} must be a string or null')
    if _integer(item['provenance_count'], field='provenance count', minimum=1) < len(provenance):
        raise RetrievalContractError('provenance count cannot be smaller than its page')


def _validate_ranking(ranking: dict[str, Any]) -> None:
    _exact_keys(ranking, _RANKING_KEYS, field='ranking')
    for field in _RANKING_KEYS - {'generation'}:
        value = ranking.get(field)
        if value is not None and not isinstance(value, str):
            raise RetrievalContractError(f'ranking {field} must be a string or null')
    generation = ranking.get('generation')
    if generation is not None:
        _integer(generation, field='ranking generation')
    identity = ranking.get('identity')
    if not isinstance(identity, str) or len(identity) != 64 or any(
        char not in '0123456789abcdef' for char in identity
    ):
        raise RetrievalContractError('ranking identity must be a full lowercase SHA-256')


def _validate_channels(channels: dict[str, Any]) -> None:
    _exact_keys(channels, _CHANNEL_KEYS, field='channel')
    for name, state in channels.items():
        if not isinstance(state, dict):
            raise RetrievalContractError(f'{name} channel state must be an object')
        _exact_keys(state, _CHANNEL_STATE_KEYS, field=f'{name} channel state')
        for field in ('attempted', 'degraded'):
            if not isinstance(state.get(field), bool):
                raise RetrievalContractError(f'{name} channel {field} must be a boolean')
        _integer(state.get('delivered'), field=f'{name} channel delivered')
        reason = state.get('reason')
        if reason is not None and not isinstance(reason, str):
            raise RetrievalContractError(f'{name} channel reason must be a string or null')


def _validate_search_semantics(
    request: RetrievalRequest,
    items: tuple[dict[str, Any], ...],
    channels: dict[str, Any],
) -> None:
    """Bind returned rows and channel arithmetic to the exact request."""
    ranks = [int(item['rank']) for item in items]
    if ranks != list(range(1, len(items) + 1)):
        raise RetrievalContractError(
            'retrieval item ranks must be contiguous and match response order'
        )
    references = [str(item['reference']) for item in items]
    if len(set(references)) != len(references):
        raise RetrievalContractError('retrieval response contains duplicate references')

    requested_channels = {
        'corpus': request.searches_corpus,
        'memory': bool(request.memory_prefixes),
    }
    for name, requested in requested_channels.items():
        state = channels[name]
        if state['attempted'] and not requested:
            raise RetrievalContractError(
                f'{name} channel attempted state does not match the request'
            )
        delivered = sum(item['channel'] == name for item in items)
        if state['delivered'] != delivered:
            raise RetrievalContractError(
                f'{name} channel delivered count does not match response items'
            )
        if not state['attempted'] and (delivered or state['degraded'] or state['reason'] is not None):
            raise RetrievalContractError(f'{name} channel did not run but claims results or a failure')


def _validate_notice(notice: dict[str, Any]) -> None:
    _closed_keys(notice, _NOTICE_KEYS, field='notice')
    if not isinstance(notice.get('code'), str) or not notice['code']:
        raise RetrievalContractError('notice code must be a non-empty string')
    message = notice.get('message')
    if message is not None and not isinstance(message, str):
        raise RetrievalContractError('notice message must be a string or null')
    reason = notice.get('reason')
    if reason is not None and not isinstance(reason, str):
        raise RetrievalContractError('notice reason must be a string or null')
    for field in ('count', 'requested', 'served'):
        value = notice.get(field)
        if value is not None:
            _integer(value, field=f'notice {field}')


def _validate_inspection(inspection: dict[str, Any]) -> None:
    """Validate the independent inspection contract at the wire boundary.

    Its nested payload has its own schema owner, so retrieval does not copy
    every field. It does require the identity and lane discriminators needed
    to render the response safely and refuses a success-shaped empty object.
    """
    from daecore.memory.evidence_inspection import INSPECTION_SCHEMA_VERSION

    if inspection.get('schema_version') != INSPECTION_SCHEMA_VERSION:
        raise RetrievalContractError(
            'unsupported inspection schema: '
            f"{inspection.get('schema_version')!r}"
        )
    if inspection.get('kind') != 'evidence_inspection':
        raise RetrievalContractError("inspection kind must be 'evidence_inspection'")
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
    if lane == 'source_document':
        if not isinstance(inspection.get('document'), dict) or not isinstance(inspection['document'].get('content'), str):
            raise RetrievalContractError('inspection document must carry indexed text')
    elif lane == 'source_projection':
        for field in ('occurrence', 'context'):
            if not isinstance(inspection.get(field), dict):
                raise RetrievalContractError(f'inspection {field} must be an object')
    else:
        if not isinstance(inspection.get('record'), dict):
            raise RetrievalContractError('inspection record must be an object')
        _validate_memory_revision(inspection['record'].get('memory_revision'), field='inspection record')
        if not isinstance(inspection.get('events'), dict):
            raise RetrievalContractError('inspection events must be an object')


def _optional_text(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise RetrievalContractError(f'{field} must be a string or null')
    text = value.strip()
    return text or None


def _absolute_cwd(value: object) -> str | None:
    text = _optional_text(value, field='cwd')
    if text is None:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise RetrievalContractError('cwd must be an absolute path')
    return os.path.abspath(path)


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
    """One closed request. Corpus scope is request-local; memory stays global."""

    mode: RetrievalMode
    query: str | None = None
    reference: str | None = None
    workspaces: str | tuple[str, ...] = 'current'
    focus: str = 'general'
    # The record kinds searched, as id prefixes; None searches every kind.
    id_prefix: tuple[str, ...] | None = None
    cwd: str | None = None
    include_bodies: bool = False
    cursor: str | None = None
    # Inclusive YYYY-MM-DD days that bound a search to evidence dated inside them.
    recorded_from: str | None = None
    recorded_to: str | None = None

    def __post_init__(self) -> None:
        from daecore.retrieval.presentation import FOCUS_VALUES
        from daecore.time_utils import civil_date

        for name in ('recorded_from', 'recorded_to'):
            try:
                civil_date(getattr(self, name))
            except ValueError as exc:
                raise RetrievalContractError(f'{name}: {exc}') from None
        if self.recorded_from and self.recorded_to and self.recorded_from > self.recorded_to:
            raise RetrievalContractError('recorded_from must not be after recorded_to')

        if self.mode not in ('search', 'inspect'):
            raise RetrievalContractError("mode must be 'search' or 'inspect'")
        if self.id_prefix is not None:
            from daecore.memory.filtering import ID_PREFIXES

            prefixes = self.id_prefix
            if (not isinstance(prefixes, list | tuple) or not prefixes
                    or any(prefix not in ID_PREFIXES for prefix in prefixes) or len(set(prefixes)) != len(prefixes)):
                raise RetrievalContractError('id_prefix must be a nonempty subset of mem_, imp_, corp_')
            chosen = tuple(prefix for prefix in ID_PREFIXES if prefix in prefixes)
            # Every kind has one spelling, whether named in full or left out.
            object.__setattr__(self, 'id_prefix', None if chosen == ID_PREFIXES else chosen)
        if not isinstance(self.include_bodies, bool):
            raise RetrievalContractError('include_bodies must be a boolean')
        if self.focus not in FOCUS_VALUES:
            raise RetrievalContractError('focus must be one of ' + ', '.join(FOCUS_VALUES))
        scope = self.workspaces
        if isinstance(scope, str):
            if scope not in {'current', 'all'}:
                raise RetrievalContractError("workspaces must be 'current', 'all', or a nonempty list of exact names")
        elif isinstance(scope, list | tuple) and scope and all(isinstance(name, str) and name.strip() for name in scope):
            if len(set(scope)) != len(scope):
                raise RetrievalContractError('workspace names must not repeat')
            scope = tuple(scope)
        else:
            raise RetrievalContractError("workspaces must be 'current', 'all', or a nonempty list of exact names")
        object.__setattr__(self, 'workspaces', scope)
        for name in ('query', 'reference', 'cursor'):
            object.__setattr__(self, name, _optional_text(getattr(self, name), field=name))
        object.__setattr__(self, 'cwd', _absolute_cwd(self.cwd))
        if self.mode == 'search':
            if self.query is None:
                raise RetrievalContractError('search requires a non-empty query')
            if self.reference is not None or self.include_bodies or self.cursor is not None:
                raise RetrievalContractError('reference, include_bodies, and cursor belong only to inspect mode')
        else:
            if self.reference is None:
                raise RetrievalContractError('inspect requires a non-empty reference')
            if (self.query is not None or scope != 'current' or self.focus != 'general' or self.id_prefix is not None
                    or self.recorded_from is not None or self.recorded_to is not None):
                raise RetrievalContractError('search options do not belong to inspect mode')

    @property
    def searches_corpus(self) -> bool:
        return self.id_prefix is None or 'corp_' in self.id_prefix

    @property
    def memory_prefixes(self) -> tuple[str, ...]:
        """The memory kinds searched; empty when the search leaves memory out."""
        return tuple(prefix for prefix in ('mem_', 'imp_') if self.id_prefix is None or prefix in self.id_prefix)

    @classmethod
    def search(cls, query: str, *, workspaces='current', focus='general', id_prefix=None, cwd=None,
               recorded_from=None, recorded_to=None):
        return cls(mode='search', query=query, workspaces=workspaces, focus=focus,
                   id_prefix=id_prefix, cwd=cwd, recorded_from=recorded_from, recorded_to=recorded_to)

    @classmethod
    def inspect(cls, reference: str, *, include_bodies=False, cursor=None, cwd=None):
        return cls(mode='inspect', reference=reference, include_bodies=include_bodies,
                   cursor=cursor, cwd=cwd)

    @classmethod
    def from_payload(cls, payload: object) -> RetrievalRequest:
        if not isinstance(payload, dict):
            raise RetrievalContractError('request body must be a JSON object')
        if type(payload.get('schema_version')) is not int or payload['schema_version'] != RETRIEVAL_REQUEST_SCHEMA_VERSION:
            raise RetrievalContractError('unsupported retrieval request schema')
        _exact_keys(payload, _REQUEST_KEYS, field='request')
        return cls(**{key: value for key, value in payload.items() if key != 'schema_version'})

    def to_payload(self) -> dict[str, Any]:
        return {
            'schema_version': RETRIEVAL_REQUEST_SCHEMA_VERSION, 'mode': self.mode,
            'query': self.query, 'reference': self.reference,
            'workspaces': list(self.workspaces) if isinstance(self.workspaces, tuple) else self.workspaces,
            'focus': self.focus, 'id_prefix': list(self.id_prefix) if self.id_prefix is not None else None,
            'cwd': self.cwd,
            'include_bodies': self.include_bodies, 'cursor': self.cursor,
            'recorded_from': self.recorded_from, 'recorded_to': self.recorded_to,
        }


@dataclass(frozen=True, slots=True)
class RetrievalResponse:
    """Closed result envelope returned by the daemon boundary."""

    mode: RetrievalMode
    ok: bool
    request: dict[str, Any]
    items: tuple[dict[str, Any], ...] = ()
    ranking: dict[str, Any] | None = None
    selection: dict[str, Any] | None = None
    pending: tuple[dict[str, str], ...] = ()
    channels: dict[str, Any] | None = None
    notices: tuple[dict[str, Any], ...] = ()
    inspection: dict[str, Any] | None = None
    error: str | None = None
    code: str | None = None
    retryable: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ('search', 'inspect'):
            raise RetrievalContractError('response mode is invalid')
        if not isinstance(self.ok, bool) or not isinstance(self.retryable, bool):
            raise RetrievalContractError('response booleans are invalid')
        if not isinstance(self.request, dict):
            raise RetrievalContractError('response request must be an object')
        if self.ok:
            if self.error is not None or self.code is not None or self.retryable:
                raise RetrievalContractError('a successful response cannot carry failure state')
            try:
                request = RetrievalRequest.from_payload(self.request)
            except RetrievalContractError as exc:
                raise RetrievalContractError(
                    f'successful response carries an invalid request: {exc}'
                ) from exc
            if request.mode != self.mode:
                raise RetrievalContractError('response mode does not match its request')
            if self.mode == 'search':
                if self.ranking is None or self.channels is None or self.inspection is not None:
                    raise RetrievalContractError(
                        'a successful search requires ranking and channels only'
                    )
                for item in self.items:
                    _validate_item(item)
                _validate_selection(self.selection, self.items)
                _validate_pending(self.pending)
                _validate_ranking(self.ranking)
                _validate_channels(self.channels)
                _validate_search_semantics(request, self.items, self.channels)
                for notice in self.notices:
                    _validate_notice(notice)
            elif (
                self.inspection is None
                or self.items
                or self.ranking is not None
                or self.selection is not None
                or self.pending
                or self.channels is not None
                or self.notices
            ):
                raise RetrievalContractError(
                    'a successful inspection carries only its inspection payload'
                )
            else:
                _validate_inspection(self.inspection)
                from daecore.evidence_identity import parse_canonical, parse_lookup

                requested = parse_lookup(request.reference)
                returned = parse_canonical(self.inspection['id'])
                if (
                    requested.kind is not returned.kind
                    or not returned.body.startswith(requested.body)
                ):
                    raise RetrievalContractError(
                        'inspection response does not match the requested reference'
                    )
        else:
            if not self.error or not self.code:
                raise RetrievalContractError('a failed response must carry error and code')
            if self.items or self.ranking is not None or self.channels is not None:
                raise RetrievalContractError('a failed response cannot carry search results')
            if self.notices or self.inspection is not None or self.selection is not None or self.pending:
                raise RetrievalContractError('a failed response cannot carry result details')
            if self.request:
                try:
                    request = RetrievalRequest.from_payload(self.request)
                except RetrievalContractError as exc:
                    raise RetrievalContractError(
                        f'failed response carries an invalid request: {exc}'
                    ) from exc
                if request.mode != self.mode:
                    raise RetrievalContractError('response mode does not match its request')

    @classmethod
    def success_search(
        cls,
        request: RetrievalRequest,
        *,
        items: list[dict[str, Any]],
        ranking: dict[str, Any],
        channels: dict[str, Any],
        selection: dict[str, Any],
        pending: list[dict[str, str]],
        notices: list[dict[str, Any]] | None = None,
    ) -> RetrievalResponse:
        return cls(
            mode='search',
            ok=True,
            request=request.to_payload(),
            items=tuple(items),
            ranking=ranking,
            channels=channels,
            selection=selection,
            pending=tuple(pending),
            notices=tuple(notices or ()),
        )

    @classmethod
    def success_inspection(
        cls,
        request: RetrievalRequest,
        inspection: dict[str, Any],
    ) -> RetrievalResponse:
        return cls(
            mode='inspect',
            ok=True,
            request=request.to_payload(),
            inspection=inspection,
        )

    @classmethod
    def failure(
        cls,
        request: RetrievalRequest | None,
        *,
        mode: RetrievalMode,
        error: str,
        code: str,
        retryable: bool = False,
    ) -> RetrievalResponse:
        return cls(
            mode=mode,
            ok=False,
            request=request.to_payload() if request is not None else {},
            error=str(error),
            code=str(code),
            retryable=retryable,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            'schema_version': RETRIEVAL_RESPONSE_SCHEMA_VERSION,
            'ok': self.ok,
            'mode': self.mode,
            'request': dict(self.request),
            'items': [dict(item) for item in self.items],
            'ranking': dict(self.ranking) if self.ranking is not None else None,
            'selection': dict(self.selection) if self.selection is not None else None,
            'pending': [dict(item) for item in self.pending],
            'channels': dict(self.channels) if self.channels is not None else None,
            'notices': [dict(item) for item in self.notices],
            'inspection': (
                dict(self.inspection) if self.inspection is not None else None
            ),
            'error': self.error,
            'code': self.code,
            'retryable': self.retryable,
        }

    @classmethod
    def from_payload(cls, payload: object) -> RetrievalResponse:
        if not isinstance(payload, dict):
            raise RetrievalContractError('response body must be a JSON object')
        if payload.get('schema_version') != RETRIEVAL_RESPONSE_SCHEMA_VERSION:
            raise RetrievalContractError(
                'unsupported retrieval response schema: '
                f"{payload.get('schema_version')!r}"
            )
        _exact_keys(payload, _RESPONSE_KEYS, field='response')
        items = payload.get('items')
        notices = payload.get('notices')
        pending = payload.get('pending')
        if not isinstance(pending, list) or not all(isinstance(row, dict) for row in pending):
            raise RetrievalContractError('pending must be an array of objects')
        if not isinstance(items, list) or not all(isinstance(row, dict) for row in items):
            raise RetrievalContractError('response items must be an array of objects')
        if not isinstance(notices, list) or not all(
            isinstance(row, dict) for row in notices
        ):
            raise RetrievalContractError('response notices must be an array of objects')
        for field in ('request',):
            if not isinstance(payload.get(field), dict):
                raise RetrievalContractError(f'response {field} must be an object')
        for field in ('ranking', 'channels', 'inspection', 'selection'):
            if payload.get(field) is not None and not isinstance(payload.get(field), dict):
                raise RetrievalContractError(f'response {field} must be an object or null')
        for field in ('error', 'code'):
            if payload.get(field) is not None and not isinstance(payload.get(field), str):
                raise RetrievalContractError(f'response {field} must be a string or null')
        return cls(
            mode=payload.get('mode'),
            ok=payload.get('ok'),
            request=dict(payload['request']),
            items=tuple(dict(row) for row in items),
            ranking=(
                dict(payload['ranking']) if payload.get('ranking') is not None else None
            ),
            channels=(
                dict(payload['channels']) if payload.get('channels') is not None else None
            ),
            notices=tuple(dict(row) for row in notices),
            selection=payload.get('selection'),
            pending=tuple(dict(row) for row in pending),
            inspection=(
                dict(payload['inspection'])
                if payload.get('inspection') is not None
                else None
            ),
            error=payload.get('error'),
            code=payload.get('code'),
            retryable=payload.get('retryable', False),
        )


__all__ = [
    'RETRIEVAL_REQUEST_SCHEMA_VERSION',
    'RETRIEVAL_RESPONSE_SCHEMA_VERSION',
    'RetrievalContractError',
    'RetrievalRequest',
    'RetrievalResponse',
]
