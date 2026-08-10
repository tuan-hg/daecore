"""Shared version-string parser for runtime version comparisons.

The explicit updater and the ``/admin/replace`` downgrade guard must agree on
what "older" means. Keeping the numeric parsing here gives those two policy
owners one comparison primitive without exposing an updater compatibility API.
"""
from __future__ import annotations


def parse_version_tuple(version: str) -> tuple[int, ...]:
    """Numeric tuple of dot-parts; only leading digits per part count.

    ``'1.2.3a4'`` becomes ``(1, 2, 3)`` — the ``a4`` suffix is dropped at
    the first non-digit so a pre-release tag never inflates the comparison
    above the matching release.

    Note: no leading-``v`` stripping is performed.  The part ``'v1'`` has
    no leading digit and resolves to ``0``; callers that receive PEP 440
    strings with a ``v`` prefix must strip it before calling this function.
    """
    parts: list[int] = []
    for part in version.split('.'):
        leading: list[str] = []
        for ch in part:
            if ch.isdigit():
                leading.append(ch)
            else:
                break
        parts.append(int(''.join(leading)) if leading else 0)
    return tuple(parts)
