"""Workspace identity: minted once per root, then persisted forever.

A ``workspace_id`` is an opaque ``ws-<base32>`` handle minted when a root is
registered and never derived again. Nothing about the workspace recomputes it:
not the Git remote, not the first commit, not the display name, and not the
current path. That is the whole point. Two checkouts of one repository — two
clones, a clone and its linked worktree, the same commit in two folders — are
two source boundaries, two permission boundaries, and therefore two
workspaces. Deriving identity from shared repository facts collapsed them into
one, which is the behavior this module exists to make impossible.

Git facts are still worth knowing, so they are collected as *provenance*: they
explain a workspace to a person reading a plan or a report. They never select
one, never repair a missing registration, and never authorize a move.

Root normalization follows the platform's default filesystem. Windows and
macOS fold case because their default volumes do; other POSIX systems do not,
because ``/srv/Repo`` and ``/srv/repo`` are genuinely different directories
there.
"""
from __future__ import annotations

import base64
import os
import re
import secrets
import subprocess
import sys
from collections.abc import Container
from dataclasses import dataclass
from pathlib import Path

from daecore.ignore_policy import linked_worktree_common_dir
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import executable_path, no_window_kwargs

_PREFIX = "ws-"
# 16 bytes of minted entropy, base32 without padding: 26 lowercase characters
# after the prefix. Collision at any realistic installation scale is not a risk
# worth a second thought, and the registry still checks.
_ID_BYTES = 16
# The qualified-name suffix a person can type. Eight base32 characters carry 40
# bits of the identity — far more separation than the tens-to-hundreds of
# workspaces one installation holds — and it stays fixed width so two rows
# printed side by side line up.
_SUFFIX_LENGTH = 8
_MINT_ATTEMPTS = 16

# Case folding is a filesystem property, not a formatting preference. Folding
# everywhere is what made two distinct POSIX roots compare equal; folding
# nowhere would register one macOS directory twice under two spellings. The
# platform's DEFAULT volume decides: NTFS and APFS are case-insensitive as
# shipped, so both fold. The minority configurations lose the same way on
# each side — a case-sensitive APFS volume folds like a case-sensitive NTFS
# directory does on Windows.
_FOLD_ROOT_CASE = os.name == "nt" or sys.platform == "darwin"


@dataclass(frozen=True)
class RootProvenance:
    """Explanatory Git facts about a root. Never identity, never selection."""

    git_remote: str | None = None
    is_linked_worktree: bool = False
    portable_remote: str | None = None

    def describe(self) -> str:
        """One short human clause, or '' when the root carries no Git facts."""
        parts: list[str] = []
        if self.git_remote:
            parts.append(self.git_remote)
        if self.is_linked_worktree:
            parts.append("linked worktree")
        return " · ".join(parts)


def _run_git(root: Path, *args: str) -> str | None:
    """Run ``git -C <root> <args>`` fail-soft; stripped stdout or None."""
    try:
        out = subprocess.run(
            [executable_path("git"), "-C", str(root), *args],
            env=child_environment(), capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
            **no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    stdout = out.stdout
    return stdout.strip() or None if isinstance(stdout, str) else None


def _normalize_remote(url: str) -> str:
    """Canonicalize a remote URL so clone-form differences read the same.

    Purely cosmetic now: two roots sharing a remote are still two workspaces.
    A stable rendering keeps `daecore add` plans and reports from showing
    the same upstream three different ways.
    """
    from urllib.parse import urlsplit

    u = url.strip()
    # SCP-style Git remotes have one precise shape. Treating every string with
    # both ``@`` and ``:`` as SCP syntax corrupted ordinary local paths such as
    # ``C:\\repos\\my@repo`` and made provenance comparisons unreliable.
    scp = re.fullmatch(r"[^/@:\\\s]+@([^/:\\\s]+):(.+)", u)
    if scp is not None:
        u = f"{scp.group(1)}/{scp.group(2)}"
    elif "://" in u:
        parsed = urlsplit(u)
        host = parsed.hostname or ""
        if parsed.port is not None:
            host = f"{host}:{parsed.port}"
        u = f"{host}{parsed.path}"
    else:
        # A filesystem remote is provenance too. Preserve the complete path;
        # only normalize separators for stable display.
        u = u.replace("\\", "/")
    u = u.rstrip("/")
    if u.endswith(".git"):
        u = u[:-4]
    return u.lower()


def portable_remote(url: str | None) -> str | None:
    """Return only a network host and path, with credentials and URL suffixes removed."""
    from urllib.parse import urlsplit

    if not url or not url.isprintable() or '\\' in url:
        return None
    value = url.strip()
    if re.match(r'^(?:[A-Za-z]|file):', value, re.IGNORECASE):
        return None
    if '://' not in value:
        match = re.fullmatch(r'(?:[^/@:\s]+@)?([^/@:\s]+):([^?#]+)(?:[?#].*)?', value)
        if match is None:
            return None
        value = f'ssh://{match[1]}/{match[2].lstrip("/")}'
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        if parsed.scheme not in {'ssh', 'https', 'http', 'git'} or not host:
            return None
        host = f'[{host}]' if ':' in host else host
        if parsed.port is not None:
            host += f':{parsed.port}'
    except ValueError:
        return None
    path = parsed.path.strip('/').lower().removesuffix('.git')
    if not path or any(c.isspace() for c in host) or any(part in {'', '.', '..'} for part in path.split('/')):
        return None
    return f'{host}/{path}'.lower()


def _git_remote_url(root: Path) -> str | None:
    url = _run_git(root, "remote", "get-url", "origin")
    if url:
        return url
    remotes = _run_git(root, "remote")
    if remotes:
        first = remotes.splitlines()[0].strip()
        if first:
            url = _run_git(root, "remote", "get-url", first)
            if url:
                return url
    return None


def normalize_root(root: str | Path) -> Path:
    """The canonical absolute form of a workspace root.

    Resolution follows symlinks and Windows short names so the same directory
    reached two ways compares equal. Case is left alone here — comparison, not
    storage, is where the platform's folding belongs (:func:`root_key`).
    """
    candidate = Path(root).expanduser()
    try:
        return candidate.resolve()
    except OSError:
        return Path(os.path.abspath(str(candidate)))


def root_key(root: str | Path) -> str:
    """Comparison key for a root: forward slashes, platform case folding."""
    text = str(Path(root)).replace("\\", "/").rstrip("/")
    return text.lower() if _FOLD_ROOT_CASE else text


def describe_root(root: str | Path) -> RootProvenance:
    """Collect the Git facts that explain a root. Fail-soft everywhere."""
    resolved = normalize_root(root)
    raw = _git_remote_url(resolved)
    return RootProvenance(
        git_remote=_normalize_remote(raw) if raw else None,
        portable_remote=portable_remote(raw),
        is_linked_worktree=linked_worktree_common_dir(resolved) is not None,
    )


def portable_root_remote(root: str | Path) -> str | None:
    """Probe only the network identity of this registered folder."""
    return portable_remote(_git_remote_url(normalize_root(root)))


def default_display_name(root: str | Path) -> str:
    """Default human-readable name for a workspace (its directory name)."""
    resolved = normalize_root(root)
    return resolved.name or str(resolved)


def mint_workspace_id(taken: Container[str] = ()) -> str:
    """Mint one fresh workspace identity that is not already ``taken``.

    ``taken`` includes registered and retained project identities. Exhausting the
    attempts means the entropy source is broken, not that the installation
    outgrew the namespace, so it raises rather than widening the id.
    """
    for _ in range(_MINT_ATTEMPTS):
        raw = secrets.token_bytes(_ID_BYTES)
        candidate = _PREFIX + base64.b32encode(raw).decode("ascii").rstrip("=").lower()
        if candidate not in taken:
            return candidate
    raise RuntimeError(
        "could not mint a distinct workspace identity; the system entropy "
        "source is not producing unique values"
    )


def is_workspace_id(token: str) -> bool:
    """True when ``token`` has the shape of a minted workspace identity."""
    if not token.startswith(_PREFIX):
        return False
    body = token[len(_PREFIX):]
    return bool(body) and all(c in "abcdefghijklmnopqrstuvwxyz234567" for c in body)


def short_suffix(workspace_id: str) -> str:
    """The typeable tail of an identity, used to disambiguate equal names."""
    body = workspace_id[len(_PREFIX):] if workspace_id.startswith(_PREFIX) else workspace_id
    if not body:
        raise ValueError(f"workspace identity {workspace_id!r} has no body")
    return body[:_SUFFIX_LENGTH]


def qualified_name(display_name: str, workspace_id: str) -> str:
    """``NAME@SUFFIX`` — the copyable form printed when names collide."""
    return f"{display_name}@{short_suffix(workspace_id)}"


def mint_workspace_source_ref(display_name: str, workspace_id: str) -> str:
    """Mint the stable human selector stored with one workspace."""
    if not display_name or not workspace_id:
        raise ValueError(
            'workspace source_ref requires a display name and workspace identity'
        )
    return qualified_name(display_name, workspace_id)


def validate_workspace_source_ref(source_ref: str, workspace_id: str) -> None:
    """Require the fixed workspace suffix while allowing a preserved name."""
    name, separator, suffix = source_ref.rpartition('@')
    if not separator or not name or suffix != short_suffix(workspace_id):
        raise ValueError(
            f'workspace source_ref {source_ref!r} does not match {workspace_id!r}'
        )


def reject_workspace_source_ref_collisions(
    records: list[tuple[str, str]],
) -> None:
    """Refuse one human selector naming two different workspaces."""
    seen: dict[str, str] = {}
    for source_ref, workspace_id in records:
        prior = seen.get(source_ref)
        if prior is not None and prior != workspace_id:
            raise ValueError(
                f'source_ref {source_ref!r} collides between {prior!r} and '
                f'{workspace_id!r}; this is an integrity failure'
            )
        seen[source_ref] = workspace_id


def reject_workspace_suffix_collisions(
    records: list[tuple[str, str]],
) -> None:
    """Refuse one displayed suffix naming two workspace identities."""
    seen: dict[str, str] = {}
    for suffix, workspace_id in records:
        prior = seen.get(suffix)
        if prior is not None and prior != workspace_id:
            raise ValueError(
                f'workspace suffix {suffix!r} collides between {prior!r} and '
                f'{workspace_id!r}; this is an integrity failure'
            )
        seen[suffix] = workspace_id


def split_qualified_name(token: str) -> tuple[str, str] | None:
    """Split ``NAME@SUFFIX`` into its parts, or None when unqualified."""
    name, sep, suffix = token.rpartition("@")
    if not sep or not name or not suffix:
        return None
    return name, suffix


__all__ = [
    "RootProvenance",
    "default_display_name",
    "describe_root",
    "is_workspace_id",
    "mint_workspace_id",
    "mint_workspace_source_ref",
    "normalize_root",
    "portable_root_remote",
    "qualified_name",
    "reject_workspace_source_ref_collisions",
    "reject_workspace_suffix_collisions",
    "root_key",
    "short_suffix",
    "split_qualified_name",
    "validate_workspace_source_ref",
]
