"""Version identity for runtime handoffs: whether two versions name one release, and whether one is older."""
from __future__ import annotations

from packaging.version import InvalidVersion, Version


def same_public_version(actual: str, expected: str) -> bool:
    """Whether two installed package versions name one release, ignoring build-local labels.

    A malformed version names no release, so it never matches.
    """
    try:
        return Version(Version(actual).public) == Version(Version(expected).public)
    except InvalidVersion:
        return False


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
