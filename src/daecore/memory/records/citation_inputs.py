"""One write's citation list, checked for shape before anything is looked up."""
from __future__ import annotations

from typing import Any

from daecore.evidence_identity import EvidenceIdentityError, parse_lookup
from daecore.memory.records.citations import (
    CITATION_QUOTE_MAX_CHARS,
    CITATION_QUOTES,
    CITED_KINDS,
    CitationError,
    CitationInput,
)

CITATION_DELTA_MAX = 32
CITATION_INPUT_FIELDS = frozenset({'target_id', 'target_path', *CITATION_QUOTES})
# The longest path a citation may name, as a file system takes it.
CITATION_PATH_MAX_CHARS = 1024


def _quote(raw: object, name: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise CitationError('invalid_request', f'{name} must be a string or null', field=name)
    if not raw.strip():
        raise CitationError('invalid_request', f'{name} must not be empty', field=name)
    if len(raw) > CITATION_QUOTE_MAX_CHARS:
        raise CitationError(
            'invalid_request',
            f'{name} must be at most {CITATION_QUOTE_MAX_CHARS} characters', field=name,
        )
    return raw


def _path(value: object, entry: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > CITATION_PATH_MAX_CHARS:
        raise CitationError('invalid_request', f'{entry}.target_path must be a file path of at most '
                            f'{CITATION_PATH_MAX_CHARS} characters', field=f'{entry}.target_path')
    return value.strip()


def _target(value: object, entry: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CitationError('invalid_request', f'{entry}.target_id must be a non-empty string',
                            field=f'{entry}.target_id')
    try:
        parsed = parse_lookup(value.strip())
    except EvidenceIdentityError as exc:
        raise CitationError(exc.code, f'{entry}.target_id: {exc}') from exc
    if parsed.kind not in CITED_KINDS:
        raise CitationError(
            'invalid_id',
            f'{entry}.target_id {parsed.text} is {parsed.kind.label} and cannot be cited; '
            'cite a memory, a corpus passage or a document',
        )
    return parsed.text


def _require_target(item: dict[str, Any], entry: str, *, editing: bool) -> None:
    """A citation names one target. An edit may leave it out and change a quote alone."""
    if not item:
        raise CitationError('invalid_request', f'{entry} names nothing to change; to bind the citation again to its '
                            'source as it reads now, name it in renew' if editing else
                            f'{entry} gives exactly one of target_id and target_path', field=entry)
    named = sum(name in item for name in ('target_id', 'target_path'))
    if named > 1 or not (named or editing):
        raise CitationError('invalid_request', f'{entry} gives {"at most" if editing else "exactly"} one of target_id '
                            'and target_path', field=entry)


def _citation(item: object, entry: str, *, editing: bool) -> CitationInput:
    if not isinstance(item, dict):
        raise CitationError('invalid_request', f'{entry} must be a citation object', field=entry)
    unknown = set(item) - CITATION_INPUT_FIELDS
    if unknown:
        raise CitationError(
            'invalid_request',
            f'{entry} carries unknown field(s): ' + ', '.join(sorted(map(str, unknown))), field=entry,
        )
    quotes: dict[str, Any] = {name: _quote(item.get(name), f'{entry}.{name}') for name in CITATION_QUOTES}
    _require_target(item, entry, editing=editing)
    return CitationInput(
        _target(item['target_id'], entry) if 'target_id' in item else None, entry=entry, **quotes,
        target_path=_path(item['target_path'], entry) if 'target_path' in item else None,
        keeps=frozenset(CITATION_QUOTES).difference(item) if editing else frozenset(),
    )


def normalize_citation_inputs(raw: object, *, field: str = 'citations', editing: bool = False) -> tuple[CitationInput, ...]:
    """Validate one public citation list, named ``field``. A refusal names the entry's position, never the text sent.
    With ``editing`` an entry may leave out what stays as it is."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise CitationError('invalid_request', f'{field} must be a list of citation objects', field=field)
    if len(raw) > CITATION_DELTA_MAX:
        raise CitationError(
            'citation_limit',
            f'{field} takes at most {CITATION_DELTA_MAX} citations in one request',
        )
    return tuple(_citation(item, f'{field}[{index}]', editing=editing) for index, item in enumerate(raw))


__all__ = ['CITATION_DELTA_MAX', 'CITATION_INPUT_FIELDS', 'CITATION_PATH_MAX_CHARS', 'normalize_citation_inputs']
