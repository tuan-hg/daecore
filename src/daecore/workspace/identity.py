"""Stable workspace-identity derivation for the multi-workspace corpus.

A `workspace_id` is a content-stable handle for one absorbed workspace,
derived (in priority order) from:

  1. the git remote URL (normalized) — stable across clones at different
     paths whenever a shared remote exists,
  2. the git first-commit hash — stable for a local repo with no remote,
  3. the normalized absolute root path — last-resort identity for a
     non-git directory.

The id is `ws-<base32>` where the base32 is the lowercased, unpadded
encoding of the first 16 bytes of a SHA-256 over the chosen material.
Git is invoked fail-soft: a missing `git`, a non-repo directory, or any
subprocess error simply falls through to the next derivation tier.
"""
from __future__ import annotations

import base64
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

from daecore.subprocesses import no_window_kwargs

_PREFIX = "ws-"


@dataclass(frozen=True)
class WorkspaceIdentity:
    """Resolved identity for a workspace root.

    `derivation` records which tier produced the id (`git_remote`,
    `git_first_commit`, or `path`) so the registry + confirm UI can show
    the operator how the workspace was identified.
    """

    workspace_id: str
    derivation: str
    git_remote: str | None
    display_name: str
    root_path: str


def _run_git(root: Path, *args: str) -> str | None:
    """Run `git -C <root> <args>` fail-soft; return stripped stdout or None."""
    try:
        out = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            **no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    val = out.stdout.strip()
    return val or None


def _normalize_remote(url: str) -> str:
    """Canonicalize a remote URL so clone-form differences hash identically.

    `git@github.com:org/repo.git`, `https://github.com/org/repo.git`, and
    `https://github.com/org/repo/` should all map to one workspace. Strip the
    trailing slash + `.git`, lowercase, and fold the scp-style `host:path`
    into `host/path`.
    """
    u = url.strip()
    # scp-style: git@host:org/repo  ->  host/org/repo
    if "://" not in u and "@" in u and ":" in u:
        after_at = u.split("@", 1)[1]
        host, _, path = after_at.partition(":")
        u = f"{host}/{path}"
    else:
        # Drop a scheme so https/ssh/git forms of the same repo agree.
        if "://" in u:
            u = u.split("://", 1)[1]
        # Drop user@ prefix on ssh URLs.
        if "@" in u:
            u = u.split("@", 1)[1]
    u = u.rstrip("/")
    if u.endswith(".git"):
        u = u[:-4]
    return u.lower()


def _git_remote_url(root: Path) -> str | None:
    """Normalized URL of `origin`, else the first configured remote, else None."""
    url = _run_git(root, "remote", "get-url", "origin")
    if url:
        return _normalize_remote(url)
    remotes = _run_git(root, "remote")
    if remotes:
        first = remotes.splitlines()[0].strip()
        if first:
            url = _run_git(root, "remote", "get-url", first)
            if url:
                return _normalize_remote(url)
    return None


def _git_first_commit(root: Path) -> str | None:
    """Root commit hash (smallest, if the history has multiple roots)."""
    out = _run_git(root, "rev-list", "--max-parents=0", "HEAD")
    if not out:
        return None
    return sorted(out.split())[0]


def _encode(material: str) -> str:
    digest = hashlib.sha256(material.encode("utf-8")).digest()[:16]
    b32 = base64.b32encode(digest).decode("ascii").rstrip("=").lower()
    return f"{_PREFIX}{b32}"


def _path_material(root: Path) -> str:
    return "path:" + str(root).replace("\\", "/").lower()


def identify_workspace(root: Path) -> WorkspaceIdentity:
    """Resolve the full identity (id + provenance) for the workspace at `root`."""
    root = Path(root).resolve()
    name = root.name or str(root)
    remote = _git_remote_url(root)
    if remote:
        return WorkspaceIdentity(
            workspace_id=_encode("remote:" + remote),
            derivation="git_remote",
            git_remote=remote,
            display_name=name,
            root_path=str(root),
        )
    commit = _git_first_commit(root)
    if commit:
        return WorkspaceIdentity(
            workspace_id=_encode("commit:" + commit),
            derivation="git_first_commit",
            git_remote=None,
            display_name=name,
            root_path=str(root),
        )
    return WorkspaceIdentity(
        workspace_id=_encode(_path_material(root)),
        derivation="path",
        git_remote=None,
        display_name=name,
        root_path=str(root),
    )


def derive_workspace_id(root: Path) -> str:
    """Stable `ws-<base32>` id for the workspace at `root`."""
    return identify_workspace(root).workspace_id


def default_display_name(root: Path) -> str:
    """Default human-readable name for a workspace (the root directory name)."""
    resolved = Path(root).resolve()
    return resolved.name or str(resolved)


__all__ = [
    "WorkspaceIdentity",
    "default_display_name",
    "derive_workspace_id",
    "identify_workspace",
]
