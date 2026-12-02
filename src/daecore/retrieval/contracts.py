"""Typed daemon boundary for relevance search and exact inspection.

The CLI and the daemon exchange one small, closed JSON contract.  The wire
shape deliberately carries the request working directory because corpus scope
is request-local; it never borrows the daemon's process directory.  Public MCP
tools do not use this wire transport, but their recall implementation consumes
the same :class:`RetrievalRequest` inside the daemon.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from . import _response_validation as response_rules
from ._contract_primitives import REQUEST_KEYS, RetrievalContractError, exact_keys
from ._request_validation import normalize_request

# Corpus results and inspected passages no longer carry a passage's own date; a file's date dates them.
RETRIEVAL_RESPONSE_SCHEMA_VERSION = 10
RetrievalMode = Literal['search', 'inspect']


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
        normalize_request(self)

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
        exact_keys(payload, REQUEST_KEYS, field='request')
        return cls(**payload)

    def to_payload(self) -> dict[str, Any]:
        return {
            'mode': self.mode,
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
        response_rules.validate_header(self)
        if self.ok:
            response_rules.require_success(self)
            request = self._checked_request('successful')
            response_rules.validate_success(self, request)
        else:
            response_rules.require_failure(self)
            if self.request:
                self._checked_request('failed')

    def _checked_request(self, outcome):
        try:
            request = RetrievalRequest.from_payload(self.request)
        except RetrievalContractError as exc:
            raise RetrievalContractError(
                f'{outcome} response carries an invalid request: {exc}'
            ) from exc
        if request.mode != self.mode:
            raise RetrievalContractError('response mode does not match its request')
        return request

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
        return cls(**response_rules.decode_response(payload))


__all__ = [
    'RETRIEVAL_RESPONSE_SCHEMA_VERSION',
    'RetrievalContractError',
    'RetrievalRequest',
    'RetrievalResponse',
]
