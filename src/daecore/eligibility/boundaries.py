"""What neither lane may take whatever a rule says: a path outside the workspace, or one inside an intrinsic folder."""
from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from daecore.filesystem_walk import INTRINSIC_SKIP_DIRS, resolved_logical_path, usable_path

# Intrinsic folder names as this platform compares them: on a system that
# ignores case, `.Daecore` is Daecore's own folder.
_INTRINSIC_KEYS = frozenset(os.path.normcase(name) for name in INTRINSIC_SKIP_DIRS)


def intrinsic_folder(parts: Iterable[str]) -> str | None:
    """The first of these folder names that no walk enters, such as `.git`."""
    return next((part for part in parts if os.path.normcase(part) in _INTRINSIC_KEYS), None)


def enters_intrinsic(parts: Iterable[str]) -> bool:
    """Whether a path through these folder names enters one no walk enters, such as `.git`."""
    return intrinsic_folder(parts) is not None


def ensure_within_repo(p: Path, repo_root: Path) -> Path:
    """Reject source paths that resolve outside `repo_root`.

    Without this fence, a configuration with `path = "~/.ssh"` or
    `path = "/etc"` would be expanded as-is, indexed, and exposed via
    the fixed MCP recall tools. Workspace containment is an intrinsic
    safety boundary: declared sources never bypass it, and no override
    exists.
    """
    return usable_path(contained_in(p, resolved_logical_path(p), resolved_logical_path(repo_root)))


def contained_in(p: Path, resolved: Path, rr: Path) -> Path:
    """``resolved``, where ``p`` leads, once it is proven to lie inside ``rr``."""
    if not resolved.is_relative_to(rr):
        raise ValueError(
            f"source path {p!s} resolves to {resolved!s} which is outside "
            f"repo_root {rr!s}. Daecore sources must live inside the "
            f"workspace root; containment is not configurable."
        )
    return resolved


def reject_intrinsic_anchor(relative: Path) -> None:
    """A source may not point INTO an intrinsic tree (`.git`, `.daecore`, …).

    VCS metadata and Daecore's own mutable state are structural boundaries
    every intake lane shares; a declared source naming one is an operator
    error, not a preference.
    """
    intrinsic = {part for part in relative.parts if os.path.normcase(part) in _INTRINSIC_KEYS}
    if intrinsic:
        raise ValueError(
            f"source path {relative.as_posix()!r} enters {sorted(intrinsic)!r}: VCS metadata "
            "and Daecore-internal state are never indexable"
        )


__all__ = [
    'contained_in',
    'ensure_within_repo',
    'enters_intrinsic',
    'intrinsic_folder',
    'reject_intrinsic_anchor',
]
