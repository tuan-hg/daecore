"""How a written destination names its target: a web address, this document, or a path."""
from __future__ import annotations

import re
from typing import Literal
from urllib.parse import unquote, urlsplit

TargetKind = Literal['self', 'path', 'rooted', 'absolute', 'name', 'address', 'id']
Target = tuple[TargetKind, str, str | None]

_SCHEME = re.compile(r'([A-Za-z][A-Za-z0-9+.-]+):')
_DRIVE = re.compile(r'[A-Za-z]:(?:/|\Z)')


def link_target(href: str) -> Target:
    """A written destination's kind, target and fragment."""
    href = href.strip()
    scheme = _SCHEME.match(href)
    if scheme is not None and scheme.group(1).lower() == 'file':
        return _file_url(href)
    if scheme is not None or href.startswith('//'):
        address, mark, fragment = href.partition('#')
        return 'address', address, unquote(fragment) if mark else None
    return _path(href)


def _path(href: str) -> Target:
    base, mark, fragment = href.partition('#')
    path = unquote(base.partition('?')[0]).replace('\\', '/')
    fragment_value = unquote(fragment) if mark else None
    if not path:
        return 'self', '', fragment_value
    if href.startswith('\\\\') or _DRIVE.match(path) or path.startswith('~'):
        return 'absolute', _absolute(path), fragment_value
    if path.startswith('/'):
        return 'rooted', collapsed_path(path, climb=False) or './', fragment_value
    return 'path', collapsed_path(path, climb=True) or './', fragment_value


def _file_url(href: str) -> Target:
    try:
        parts = urlsplit(href)
    except ValueError:
        # A malformed address still names no indexed path; it stays unresolved.
        return 'absolute', _absolute(href[len('file:'):]), None
    path = unquote(parts.path)
    if re.match(r'/[A-Za-z]:', path):
        path = path[1:]
    host = parts.netloc.lower()
    if host and host != 'localhost':
        path = f'//{parts.netloc}{path}'
    fragment = unquote(parts.fragment) if '#' in href else None
    return 'absolute', _absolute(path), fragment


def _absolute(path: str) -> str:
    path = path.replace('\\', '/')
    prefix = '//' if path.startswith('//') else '/' if path.startswith('/') else ''
    return prefix + collapsed_path(path[len(prefix):], climb=False)


def collapsed_path(path: str, *, climb: bool) -> str:
    """Collapse empty and ``.`` segments and ``name/..`` pairs; keep a trailing slash."""
    parts: list[str] = []
    for segment in path.split('/'):
        if segment == '..' and parts and parts[-1] != '..':
            parts.pop()
        elif segment not in ('', '.') and (climb or segment != '..'):
            parts.append(segment)
    joined = '/'.join(parts)
    if not path.endswith('/'):
        return joined
    return joined + '/' if joined else './'


__all__ = ['TargetKind', 'collapsed_path', 'link_target']
