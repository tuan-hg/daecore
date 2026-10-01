"""Version ordering for daemon handoffs: whether a caller's version is older than the running one."""
from __future__ import annotations

from packaging.version import InvalidVersion, Version


def is_downgrade(target: str, current: str) -> bool:
    """Return True when `target` is a strictly older version than `current`.

    Release candidates and local release identities follow PEP 440. A malformed
    identity fails closed as a refusal: an unparseable caller must never gain
    permission to drain a known running daemon. Equal versions are not a
    downgrade.
    """
    try:
        return Version(target) < Version(current)
    except InvalidVersion:
        return True
