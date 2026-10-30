"""Ordered normalization of retrieval request fields."""
from __future__ import annotations

import os
from pathlib import Path

from ._contract_primitives import RetrievalContractError


def optional_text(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise RetrievalContractError(f'{field} must be a string or null')
    text = value.strip()
    return text or None


def absolute_cwd(value: object) -> str | None:
    text = optional_text(value, field='cwd')
    if text is None:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise RetrievalContractError('cwd must be an absolute path')
    return os.path.abspath(path)


def normalize_request(request) -> None:
    """Normalize the admitted request without changing validation priority."""
    from daecore.retrieval.presentation import FOCUS_VALUES

    _recorded_days(request)
    if request.mode not in ('search', 'inspect'):
        raise RetrievalContractError("mode must be 'search' or 'inspect'")
    _id_prefixes(request)
    if not isinstance(request.include_bodies, bool):
        raise RetrievalContractError('include_bodies must be a boolean')
    if request.focus not in FOCUS_VALUES:
        raise RetrievalContractError('focus must be one of ' + ', '.join(FOCUS_VALUES))
    _workspaces(request)
    for name in ('query', 'reference', 'cursor'):
        object.__setattr__(request, name, optional_text(getattr(request, name), field=name))
    object.__setattr__(request, 'cwd', absolute_cwd(request.cwd))
    _mode_fields(request)


def _recorded_days(request):
    from daecore.time_utils import civil_date

    for name in ('recorded_from', 'recorded_to'):
        try:
            civil_date(getattr(request, name))
        except ValueError as exc:
            raise RetrievalContractError(f'{name}: {exc}') from None
    if request.recorded_from and request.recorded_to and request.recorded_from > request.recorded_to:
        raise RetrievalContractError('recorded_from must not be after recorded_to')


def _id_prefixes(request):
    if request.id_prefix is not None:
        from daecore.memory.filtering import ID_PREFIXES

        prefixes = request.id_prefix
        if (not isinstance(prefixes, list | tuple) or not prefixes
                or any(prefix not in ID_PREFIXES for prefix in prefixes) or len(set(prefixes)) != len(prefixes)):
            raise RetrievalContractError('id_prefix must be a nonempty subset of mem_, imp_, corp_')
        chosen = tuple(prefix for prefix in ID_PREFIXES if prefix in prefixes)
        # Every kind has one spelling, whether named in full or left out.
        object.__setattr__(request, 'id_prefix', None if chosen == ID_PREFIXES else chosen)


def _workspaces(request):
    scope = request.workspaces
    if isinstance(scope, str):
        if scope not in {'current', 'all'}:
            raise RetrievalContractError("workspaces must be 'current', 'all', or a nonempty list of exact names")
    elif isinstance(scope, list | tuple) and scope and all(isinstance(name, str) and name.strip() for name in scope):
        if len(set(scope)) != len(scope):
            raise RetrievalContractError('workspace names must not repeat')
        scope = tuple(scope)
    else:
        raise RetrievalContractError("workspaces must be 'current', 'all', or a nonempty list of exact names")
    object.__setattr__(request, 'workspaces', scope)


def _mode_fields(request):
    if request.mode == 'search':
        if request.query is None:
            raise RetrievalContractError('search requires a non-empty query')
        if request.reference is not None or request.include_bodies or request.cursor is not None:
            raise RetrievalContractError('reference, include_bodies, and cursor belong only to inspect mode')
    else:
        if request.reference is None:
            raise RetrievalContractError('inspect requires a non-empty reference')
        if (request.query is not None or request.workspaces != 'current' or request.focus != 'general' or request.id_prefix is not None
                or request.recorded_from is not None or request.recorded_to is not None):
            raise RetrievalContractError('search options do not belong to inspect mode')
