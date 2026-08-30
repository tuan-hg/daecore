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

RETRIEVAL_REQUEST_SCHEMA_VERSION = 1
RETRIEVAL_RESPONSE_SCHEMA_VERSION = 1
DEFAULT_RETRIEVAL_LIMIT = 10
MAX_RETRIEVAL_LIMIT = 50

RetrievalMode = Literal['search', 'inspect']
RetrievalType = Literal['memory', 'corpus']

_REQUEST_KEYS = frozenset({
    'schema_version',
    'mode',
    'query',
    'reference',
    'limit',
    'workspace',
    'all_workspaces',
    'result_type',
    'cwd',
    'include_bodies',
    'cursor',
})
_RESPONSE_KEYS = frozenset({
    'schema_version',
    'ok',
    'mode',
    'request',
    'items',
    'ranking',
    'channels',
    'notices',
    'inspection',
    'error',
    'code',
    'retryable',
})
_ITEM_KEYS = frozenset({
    'reference', 'kind', 'channel', 'rank', 'score', 'score_kind', 'excerpt',
    'source', 'source_path', 'section_path', 'origin', 'standing', 'lifecycle',
    'continuity_cue', 'annotations', 'evidence', 'fused_rank', 'hybrid_rank',
    'pending_projection',
})
_RANKING_KEYS = frozenset({
    'pipeline', 'fusion', 'embedder', 'reranker', 'reranker_state',
    'generation', 'index_signature', 'memory_pipeline', 'identity',
})
_CHANNEL_KEYS = frozenset({'corpus', 'memory'})
_CHANNEL_STATE_KEYS = frozenset({'attempted', 'delivered', 'degraded', 'reason'})
_NOTICE_KEYS = frozenset({'code', 'message', 'count', 'requested', 'served', 'reason'})


class RetrievalContractError(ValueError):
    """The caller supplied or received a retrieval shape this runtime rejects."""


def _closed_keys(value: dict[str, Any], allowed: frozenset[str], *, field: str) -> None:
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


def _validate_item(item: dict[str, Any]) -> None:
    _exact_keys(item, _ITEM_KEYS, field='retrieval item')
    reference = item.get('reference')
    if not isinstance(reference, str) or not reference:
        raise RetrievalContractError('retrieval item reference must be a non-empty string')
    kind = item.get('kind')
    if kind not in {'owned_memory', 'imported_memory', 'corpus'}:
        raise RetrievalContractError('retrieval item kind is invalid')
    channel = item.get('channel')
    if channel not in {'memory', 'corpus'}:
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
        'origin', 'standing', 'continuity_cue',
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
    if len(items) > request.limit:
        raise RetrievalContractError(
            'retrieval response exceeds the requested result limit'
        )
    ranks = [int(item['rank']) for item in items]
    if ranks != list(range(1, len(items) + 1)):
        raise RetrievalContractError(
            'retrieval item ranks must be contiguous and match response order'
        )
    references = [str(item['reference']) for item in items]
    if len(set(references)) != len(references):
        raise RetrievalContractError('retrieval response contains duplicate references')

    expected_attempted = {
        'corpus': request.result_type != 'memory',
        'memory': request.result_type != 'corpus',
    }
    for name, attempted in expected_attempted.items():
        state = channels[name]
        if state['attempted'] is not attempted:
            raise RetrievalContractError(
                f'{name} channel attempted state does not match the request'
            )
        delivered = sum(item['channel'] == name for item in items)
        if state['delivered'] != delivered:
            raise RetrievalContractError(
                f'{name} channel delivered count does not match response items'
            )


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
    reference = inspection.get('reference')
    if not isinstance(reference, str) or not reference:
        raise RetrievalContractError('inspection reference must be a non-empty string')
    from daecore.evidence_identity import (
        EvidenceIdentityError,
        EvidenceKind,
        parse_canonical,
    )

    try:
        parsed = parse_canonical(reference)
    except EvidenceIdentityError as exc:
        raise RetrievalContractError(
            f'inspection reference is not canonical: {exc}'
        ) from exc
    lane = inspection.get('lane')
    if lane not in {'owned_memory', 'mirrored_memory', 'source_projection'}:
        raise RetrievalContractError('inspection lane is invalid')
    expected_lane = {
        EvidenceKind.MEMORY: 'owned_memory',
        EvidenceKind.IMPORTED: 'mirrored_memory',
        EvidenceKind.CORPUS: 'source_projection',
    }.get(parsed.kind)
    if lane != expected_lane:
        raise RetrievalContractError(
            'inspection reference kind and lane do not agree'
        )
    if lane == 'source_projection':
        for field in ('occurrence', 'context'):
            if not isinstance(inspection.get(field), dict):
                raise RetrievalContractError(f'inspection {field} must be an object')
    else:
        if not isinstance(inspection.get('record'), dict):
            raise RetrievalContractError('inspection record must be an object')
        if not isinstance(inspection.get('events'), dict):
            raise RetrievalContractError('inspection events must be an object')
        if not isinstance(inspection.get('edges'), list):
            raise RetrievalContractError('inspection edges must be an array')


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
    """One validated search or exact-inspection request.

    ``workspace`` and ``all_workspaces`` affect only the corpus channel.
    Generated and imported memory remain installation-global.  Inspection has
    no relevance or workspace parameters because it resolves one typed
    reference deliberately.
    """

    mode: RetrievalMode
    query: str | None = None
    reference: str | None = None
    limit: int = DEFAULT_RETRIEVAL_LIMIT
    workspace: str | None = None
    all_workspaces: bool = False
    result_type: RetrievalType | None = None
    cwd: str | None = None
    include_bodies: bool = False
    cursor: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in {'search', 'inspect'}:
            raise RetrievalContractError("mode must be 'search' or 'inspect'")
        if isinstance(self.limit, bool) or not isinstance(self.limit, int):
            raise RetrievalContractError('limit must be an integer')
        if not 1 <= self.limit <= MAX_RETRIEVAL_LIMIT:
            raise RetrievalContractError(
                f'limit must be between 1 and {MAX_RETRIEVAL_LIMIT}'
            )
        if self.result_type not in {None, 'memory', 'corpus'}:
            raise RetrievalContractError("result_type must be 'memory', 'corpus', or null")
        if not isinstance(self.all_workspaces, bool):
            raise RetrievalContractError('all_workspaces must be a boolean')
        if not isinstance(self.include_bodies, bool):
            raise RetrievalContractError('include_bodies must be a boolean')
        if self.workspace is not None and self.all_workspaces:
            raise RetrievalContractError('workspace and all_workspaces are mutually exclusive')

        query = _optional_text(self.query, field='query')
        reference = _optional_text(self.reference, field='reference')
        workspace = _optional_text(self.workspace, field='workspace')
        cursor = _optional_text(self.cursor, field='cursor')
        cwd = _absolute_cwd(self.cwd)
        object.__setattr__(self, 'query', query)
        object.__setattr__(self, 'reference', reference)
        object.__setattr__(self, 'workspace', workspace)
        object.__setattr__(self, 'cursor', cursor)
        object.__setattr__(self, 'cwd', cwd)

        if self.mode == 'search':
            if query is None:
                raise RetrievalContractError('search requires a non-empty query')
            if reference is not None or self.include_bodies or cursor is not None:
                raise RetrievalContractError(
                    'reference, include_bodies, and cursor belong only to inspect mode'
                )
            if self.result_type == 'memory' and (
                workspace is not None or self.all_workspaces
            ):
                raise RetrievalContractError(
                    'workspace selection applies only to searches that include corpus'
                )
        else:
            if reference is None:
                raise RetrievalContractError('inspect requires a non-empty reference')
            if (
                query is not None
                or workspace is not None
                or self.all_workspaces
                or self.result_type is not None
            ):
                raise RetrievalContractError(
                    'inspect does not accept query, workspace, all_workspaces, or result_type'
                )

    @property
    def corpus_selector(self) -> str | None:
        if self.all_workspaces:
            return 'all'
        return self.workspace

    @classmethod
    def search(
        cls,
        query: str,
        *,
        limit: int = DEFAULT_RETRIEVAL_LIMIT,
        workspace: str | None = None,
        all_workspaces: bool = False,
        result_type: RetrievalType | None = None,
        cwd: str | None = None,
    ) -> RetrievalRequest:
        return cls(
            mode='search',
            query=query,
            limit=limit,
            workspace=workspace,
            all_workspaces=all_workspaces,
            result_type=result_type,
            cwd=cwd,
        )

    @classmethod
    def inspect(
        cls,
        reference: str,
        *,
        include_bodies: bool = False,
        cursor: str | None = None,
        cwd: str | None = None,
    ) -> RetrievalRequest:
        return cls(
            mode='inspect',
            reference=reference,
            cwd=cwd,
            include_bodies=include_bodies,
            cursor=cursor,
        )

    @classmethod
    def from_payload(cls, payload: object) -> RetrievalRequest:
        if not isinstance(payload, dict):
            raise RetrievalContractError('request body must be a JSON object')
        if payload.get('schema_version') != RETRIEVAL_REQUEST_SCHEMA_VERSION:
            raise RetrievalContractError(
                'unsupported retrieval request schema: '
                f"{payload.get('schema_version')!r}"
            )
        _exact_keys(payload, _REQUEST_KEYS, field='request')
        return cls(
            mode=payload.get('mode'),
            query=payload.get('query'),
            reference=payload.get('reference'),
            limit=payload.get('limit', DEFAULT_RETRIEVAL_LIMIT),
            workspace=payload.get('workspace'),
            all_workspaces=payload.get('all_workspaces', False),
            result_type=payload.get('result_type'),
            cwd=payload.get('cwd'),
            include_bodies=payload.get('include_bodies', False),
            cursor=payload.get('cursor'),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            'schema_version': RETRIEVAL_REQUEST_SCHEMA_VERSION,
            'mode': self.mode,
            'query': self.query,
            'reference': self.reference,
            'limit': self.limit,
            'workspace': self.workspace,
            'all_workspaces': self.all_workspaces,
            'result_type': self.result_type,
            'cwd': self.cwd,
            'include_bodies': self.include_bodies,
            'cursor': self.cursor,
        }


@dataclass(frozen=True, slots=True)
class RetrievalResponse:
    """Closed result envelope returned by the daemon boundary."""

    mode: RetrievalMode
    ok: bool
    request: dict[str, Any]
    items: tuple[dict[str, Any], ...] = ()
    ranking: dict[str, Any] | None = None
    channels: dict[str, Any] | None = None
    notices: tuple[dict[str, Any], ...] = ()
    inspection: dict[str, Any] | None = None
    error: str | None = None
    code: str | None = None
    retryable: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {'search', 'inspect'}:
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
                _validate_ranking(self.ranking)
                _validate_channels(self.channels)
                _validate_search_semantics(request, self.items, self.channels)
                for notice in self.notices:
                    _validate_notice(notice)
            elif (
                self.inspection is None
                or self.items
                or self.ranking is not None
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
                returned = parse_canonical(self.inspection['reference'])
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
            if self.notices or self.inspection is not None:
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
        notices: list[dict[str, Any]] | None = None,
    ) -> RetrievalResponse:
        return cls(
            mode='search',
            ok=True,
            request=request.to_payload(),
            items=tuple(items),
            ranking=ranking,
            channels=channels,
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
        if not isinstance(items, list) or not all(isinstance(row, dict) for row in items):
            raise RetrievalContractError('response items must be an array of objects')
        if not isinstance(notices, list) or not all(
            isinstance(row, dict) for row in notices
        ):
            raise RetrievalContractError('response notices must be an array of objects')
        for field in ('request',):
            if not isinstance(payload.get(field), dict):
                raise RetrievalContractError(f'response {field} must be an object')
        for field in ('ranking', 'channels', 'inspection'):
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
    'DEFAULT_RETRIEVAL_LIMIT',
    'MAX_RETRIEVAL_LIMIT',
    'RETRIEVAL_REQUEST_SCHEMA_VERSION',
    'RETRIEVAL_RESPONSE_SCHEMA_VERSION',
    'RetrievalContractError',
    'RetrievalRequest',
    'RetrievalResponse',
]
