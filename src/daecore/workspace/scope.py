"""Request-local workspace scope: one typed answer per request.

Every corpus read is scoped by evidence the *current request* carries — the
directory the caller is working in, or a selector the caller named. There is no
machine-global "current workspace" to consult, no daemon working directory to
fall back on, and no memory of what the previous request resolved. A daemon
serving two hosts from two checkouts answers each one from its own evidence.

The result is a discriminated value rather than an optional string. That
distinction is load-bearing: a falsey workspace id used to mean "do not narrow",
which quietly turned a request whose scope could not be established into a read
of every workspace at once. Here ``unresolved`` is a state with a reason
attached, and the reason survives all the way to the sentence the caller reads.
"""
from __future__ import annotations

import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from daecore.ignore_policy import linked_worktree_common_dir
from daecore.workspace.identity import (
    is_workspace_id,
    normalize_root,
    qualified_name,
    root_key,
    short_suffix,
    split_qualified_name,
)

# Why a request has no workspace. Each maps to one sentence a person can act on.
UnresolvedReason = Literal[
    "no_request_root",
    "unusable_request_root",
    "outside_registered_roots",
    "no_workspaces_registered",
    "workspace_disabled",
    "workspace_unavailable",
    "registry_unreadable",
]

_REASON_PROSE: dict[str, str] = {
    "no_request_root": (
        "this request carried no working directory, so no workspace could be "
        "identified"
    ),
    "unusable_request_root": (
        "this request's working directory could not be read as a path"
    ),
    "outside_registered_roots": (
        "this request's working directory is not inside any registered "
        "workspace"
    ),
    "no_workspaces_registered": "no workspace has been registered yet",
    "workspace_disabled": "the resolved workspace is disabled",
    "workspace_unavailable": "the workspace is unavailable or waiting for its corpus to catch up",
    "registry_unreadable": "the workspace registry could not be read",
}

_REASON_REMEDY: dict[str, str] = {
    "no_request_root": "run from inside a registered workspace, or name one",
    "unusable_request_root": "run from inside a registered workspace",
    "outside_registered_roots": "`daecore add <path>` registers it",
    "no_workspaces_registered": "`daecore add <path>` registers one",
    "workspace_disabled": "`daecore enable <workspace>` restores it",
    "workspace_unavailable": "restore the folder, then refresh that workspace if automatic sync is off",
    "registry_unreadable": "`daecore doctor` reports the registry state",
}


def _reason_sentences(
    reason: str | None, display_name: str | None = None,
) -> tuple[str, str]:
    """The (cause, remedy) pair for one unresolved reason.

    A disabled workspace is named when the resolution knew which one it was —
    a remedy that tells someone to enable a workspace without saying which is
    not a remedy. So is the workspace a linked worktree came from: registering
    the worktree would index a second copy of a folder that may soon be gone.
    """
    cause = _REASON_PROSE.get(reason or "", "the request workspace is unknown")
    remedy = _REASON_REMEDY.get(reason or "", "")
    if reason == "workspace_disabled" and display_name:
        cause = f"the workspace {display_name!r} owning this directory is disabled"
        remedy = f"`daecore enable {command_argument(display_name)}` restores it"
    elif reason == "outside_registered_roots" and display_name:
        cause = f"this request's working directory is a linked worktree of the workspace {display_name!r}"
        remedy = "name that workspace to search the documents indexed from its main checkout"
    return cause, remedy


class WorkspaceSelectorError(ValueError):
    """An explicit selector named something that cannot be honored."""


class AmbiguousWorkspaceError(WorkspaceSelectorError):
    """A display name matched more than one workspace.

    Carries the matches so the caller can print copyable qualified names
    instead of choosing one. Choosing would silently scope a read to the wrong
    checkout, which is exactly the ambiguity this resolver must refuse.
    """

    def __init__(self, token: str, matches: tuple) -> None:
        self.token = token
        self.matches = tuple(matches)
        rows = ", ".join(
            qualified_name(entry.display_name, entry.workspace_id)
            for entry in self.matches
        )
        super().__init__(
            f"workspace name {token!r} matches {len(self.matches)} workspaces "
            f"({rows}); name one exactly"
        )


class WorkspaceSuffixCollision(WorkspaceSelectorError):
    """Two registered workspaces produced the same qualified-name suffix.

    An integrity condition, not a tie to break. The suffix is derived from
    immutable identity, so a collision means the identity space itself is
    damaged and no selection from it can be trusted.
    """


@dataclass(frozen=True)
class WorkspaceScope:
    """The workspace one request resolved to, or why it did not."""

    state: Literal["resolved", "unresolved"]
    workspace_id: str | None = None
    display_name: str | None = None
    root_path: str | None = None
    reason: UnresolvedReason | None = None

    def __post_init__(self) -> None:
        if self.state == "resolved":
            if not self.workspace_id:
                raise ValueError("a resolved workspace scope requires an id")
            if self.reason is not None:
                raise ValueError("a resolved workspace scope carries no reason")
        elif self.workspace_id is not None:
            raise ValueError("an unresolved workspace scope carries no id")
        elif self.reason is None:
            raise ValueError("an unresolved workspace scope requires a reason")

    @property
    def resolved(self) -> bool:
        return self.state == "resolved"

    @classmethod
    def of(cls, entry) -> WorkspaceScope:
        return cls(
            state="resolved",
            workspace_id=entry.workspace_id,
            display_name=entry.display_name,
            root_path=entry.root_path,
        )

    @classmethod
    def unresolved(
        cls,
        reason: UnresolvedReason,
        *,
        display_name: str | None = None,
        root_path: str | None = None,
    ) -> WorkspaceScope:
        """Unresolved, optionally naming the workspace the refusal is about.

        A request inside a disabled or unavailable registered root names it, so
        the reader knows which workspace to restore; a request from a linked
        worktree of a registered checkout names that checkout's workspace. The
        identity stays absent either way — an unresolved scope must never be
        usable as a resolved one.
        """
        return cls(
            state="unresolved",
            reason=reason,
            display_name=display_name,
            root_path=root_path,
        )

    def explain(self) -> str:
        """One sentence naming the cause and the remedy."""
        if self.state == "resolved":
            return f"{self.display_name} ({self.root_path})"
        cause, remedy = _reason_sentences(self.reason, self.display_name)
        return f"{cause}; {remedy}" if remedy else cause


CORPUS_UNRESOLVED_CODE = "corpus_workspace_unresolved"
# What an agent also needs to know: which channels the empty result covers.
_CHANNEL_NOTE = "; the source channel was empty and the global memory channel remained enabled."


# How many enabled workspaces a reply names before it counts the rest.
_NAMED_WORKSPACES_MAX = 8


def named_workspaces(names: tuple[str, ...]) -> str:
    """The first names a reply lists, then how many more; ``none`` without any."""
    shown = ", ".join(names[:_NAMED_WORKSPACES_MAX]) or "none"
    extra = len(names) - _NAMED_WORKSPACES_MAX
    return shown + (f" and {extra} more" if extra > 0 else "")


def unresolved_notice(
    reason: str | None, display_name: str | None = None, enabled: tuple[str, ...] | None = None,
) -> str:
    """The typed sentence a caller reads when the corpus channel is empty.

    One code, one cause, one remedy. The code is stable and greppable; the rest
    names why THIS request resolved to no workspace instead of listing every
    way a request could fail to. ``display_name`` names the workspace when the
    reason is about one in particular (a disabled workspace the request landed
    inside). ``enabled`` names the workspaces a request could select instead,
    and is None when the registry could not be read to say.
    """
    cause, remedy = _reason_sentences(reason, display_name)
    tail = f" ({remedy})" if remedy else ""
    if enabled is not None:
        tail += f"; enabled workspaces: {named_workspaces(enabled)}"
    return f"{CORPUS_UNRESOLVED_CODE}: {cause}{tail}{_CHANNEL_NOTE}"


def notice_cause(message: str) -> str:
    """A person's reading of :func:`unresolved_notice`: the cause and its
    remedy, without the code and the channel note an agent reads."""
    return message.removeprefix(f"{CORPUS_UNRESOLVED_CODE}: ").removesuffix(_CHANNEL_NOTE)


def resolve_request_scope(registry, request_root) -> WorkspaceScope:
    """Resolve one request's corpus workspace from its own root evidence.

    ``request_root`` is the working directory the request carried. A directory
    inside a registered root resolves to that workspace, deepest root first so
    a workspace absorbed inside another still owns its own files. Anything else
    — absent, unreadable, outside every root, or inside a disabled workspace —
    is unresolved with the reason attached. No other evidence is consulted.
    """
    if registry is None:
        return WorkspaceScope.unresolved("registry_unreadable")
    if not registry.workspaces:
        return WorkspaceScope.unresolved("no_workspaces_registered")
    if request_root is None or not str(request_root).strip():
        return WorkspaceScope.unresolved("no_request_root")
    try:
        # Transport metadata is evidence supplied by another process. Unlike
        # the CLI's own Path.cwd(), a relative value has no trustworthy base;
        # resolving it against the daemon cwd could select an unrelated
        # checkout served by the same singleton daemon.
        expanded = Path(str(request_root)).expanduser()
        if not expanded.is_absolute():
            return WorkspaceScope.unresolved("unusable_request_root")
        spelling = str(expanded).replace('\\', '/')
        if os.name == 'nt' and spelling.startswith(('//?/', '//./', '/??/')):
            return WorkspaceScope.unresolved('unusable_request_root')
        lexical = _deepest_owner(registry, root_key(os.path.abspath(expanded)))
        if os.name == 'nt' and spelling.startswith('//') and lexical is None:
            return WorkspaceScope.unresolved('outside_registered_roots')
        if lexical is not None and (lexical.disabled or lexical.availability != 'available'):
            return WorkspaceScope.unresolved(
                'workspace_disabled' if lexical.disabled else 'workspace_unavailable',
                display_name=display_label(lexical, registry), root_path=lexical.root_path,
            )
        candidate = normalize_root(request_root)
    except (OSError, TypeError, ValueError):
        return WorkspaceScope.unresolved("unusable_request_root")

    best = _deepest_owner(registry, root_key(candidate))
    if best is None:
        return WorkspaceScope.unresolved(
            "outside_registered_roots", display_name=_linked_worktree_owner(registry, candidate),
        )
    if best.disabled:
        return WorkspaceScope.unresolved(
            "workspace_disabled",
            display_name=display_label(best, registry),
            root_path=str(best.root_path),
        )
    if best.availability != 'available':
        return WorkspaceScope.unresolved(
            'workspace_unavailable', display_name=display_label(best, registry),
            root_path=str(best.root_path),
        )
    return WorkspaceScope.of(best)


def _linked_worktree_owner(registry, directory: Path) -> str | None:
    """The serving workspace that holds the main checkout of ``directory``'s worktree.

    Git only explains the refusal here. The request stays unresolved, so this
    name selects nothing unless the caller chooses to send it back. A bare
    repository has no main checkout to name.
    """
    common_dir = linked_worktree_common_dir(directory)
    if common_dir is None or os.path.normcase(common_dir.name) != ".git":
        return None
    owner = _deepest_owner(registry, root_key(normalize_root(common_dir.parent)))
    if owner is None or owner.disabled or owner.availability != "available":
        return None
    return display_label(owner, registry)


def _entry_root_key(entry) -> str:
    """Intake resolved the stored root; scope reads never probe foreign drives."""
    return root_key(entry.root_path)


def _deepest_owner(registry, target: str):
    """The registered entry whose root contains ``target``; deepest root wins.

    The one containment scan every resolver shares: a workspace registered
    inside another still owns its own files, so the longest containing root is
    the owner.
    """
    best = None
    best_len = -1
    for entry in registry.workspaces:
        entry_root = _entry_root_key(entry)
        if target == entry_root or target.startswith(entry_root + "/"):
            if len(entry_root) > best_len:
                best, best_len = entry, len(entry_root)
    return best


def workspace_owning_path(registry, path):
    """The registered workspace containing ``path``, disabled ones included.

    Watcher and build paths need containment regardless of availability — a
    disabled workspace still owns its files, it just does not serve them.
    """
    if registry is None or not registry.workspaces:
        return None
    try:
        supplied = Path(path).expanduser()
        if supplied.is_absolute():
            lexical = _deepest_owner(registry, root_key(supplied.absolute()))
            if lexical is not None and (lexical.disabled or lexical.availability != 'available'):
                return lexical
        candidate = normalize_root(path)
    except (OSError, TypeError, ValueError):
        return None
    return _deepest_owner(registry, root_key(candidate))


def workspace_at_root(registry, root):
    """The registered workspace whose root is exactly ``root``, or None.

    Exact identity of location, not containment: this is what makes repeating
    `daecore add` against an already-registered root an honest no-op rather
    than a second registration of the same directory.
    """
    if registry is None:
        return None
    try:
        target = root_key(normalize_root(root))
    except (OSError, TypeError, ValueError):
        return None
    for entry in registry.workspaces:
        if _entry_root_key(entry) == target:
            return entry
    return None


def workspaces_under_root(registry, root):
    """Registered workspaces whose roots lie strictly inside ``root``.

    Intake and reattachment refuse a destination that would swallow one: under
    minted identity a parent root would index the contained workspace's files
    a second time under its own identity, and the watcher's deepest-root-wins
    routing would then never refresh the parent's duplicate rows.
    """
    if registry is None or not registry.workspaces:
        return ()
    try:
        target = root_key(normalize_root(root))
    except (OSError, TypeError, ValueError):
        return ()
    return tuple(
        entry for entry in registry.workspaces
        if _entry_root_key(entry).startswith(target + "/")
    )


def _assert_suffixes_distinct(entries) -> None:
    seen: dict[str, str] = {}
    for entry in entries:
        suffix = short_suffix(entry.workspace_id)
        previous = seen.get(suffix)
        if previous is not None and previous != entry.workspace_id:
            raise WorkspaceSuffixCollision(
                f"workspaces {previous} and {entry.workspace_id} share the "
                f"qualified-name suffix {suffix!r}; the identity space is "
                "damaged and no name can be resolved from it"
            )
        seen[suffix] = entry.workspace_id


def resolve_selector(registry, token: str):
    """Resolve one caller-supplied workspace selector to exactly one entry.

    Accepts a full identity, a ``NAME@SUFFIX`` qualified name, or a plain
    display name that is unique. A plain name matching several workspaces
    raises :class:`AmbiguousWorkspaceError` carrying every match, so the caller
    prints them rather than picking one.
    """
    if registry is None or not registry.workspaces:
        raise WorkspaceSelectorError(
            f"workspace {token!r} was named but no workspaces are registered; "
            "run `daecore add <path>`"
        )
    text = str(token).strip()
    if not text:
        raise WorkspaceSelectorError("a workspace selector cannot be blank")

    if is_workspace_id(text):
        entry = registry.get(text)
        if entry is not None:
            return entry
        # The token merely has the shape of an identity. Fall through: a
        # workspace whose folder is literally named `ws-something` must still
        # be reachable by its name.

    _assert_suffixes_distinct(registry.workspaces)

    split = split_qualified_name(text)
    if split is not None:
        name, suffix = split
        matches = tuple(
            entry for entry in registry.workspaces
            if entry.display_name == name
            and short_suffix(entry.workspace_id) == suffix.lower()
        )
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise AmbiguousWorkspaceError(text, matches)
        # No qualified match. Fall through with the whole token: a directory
        # named `service@v2` gives a display name containing `@`, and that
        # workspace must still be reachable by its own name.

    matches = tuple(
        entry for entry in registry.workspaces if entry.display_name == text
    )
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise WorkspaceSelectorError(f"workspace {text!r} is not registered")
    raise AmbiguousWorkspaceError(text, matches)


def display_label(entry, registry=None) -> str:
    """How a workspace is named in ordinary output.

    The display name alone when it is unique in this installation, and the
    qualified ``NAME@SUFFIX`` form when it is not. The full identity is
    internal and stays out of human output either way.
    """
    if registry is None:
        return entry.display_name
    duplicates = sum(
        1 for other in registry.workspaces
        if other.display_name == entry.display_name
    )
    if duplicates <= 1:
        return entry.display_name
    return qualified_name(entry.display_name, entry.workspace_id)


def command_argument(value: str) -> str:
    """One copyable shell argument for a human-facing repair command."""
    text = str(value)
    if text and all(char.isalnum() or char in "._@-" for char in text):
        return text
    if os.name != "nt":
        return shlex.quote(text)

    # Copyable Windows commands target PowerShell, whose literal strings do
    # not expand $, backticks or ampersands. Process argv quoting is different.
    return "'" + text.replace("'", "''") + "'"


def selector_argument(entry, registry=None) -> str:
    """The name-first selector rendered safely inside a command line."""
    return command_argument(display_label(entry, registry))


__all__ = [
    "AmbiguousWorkspaceError",
    "UnresolvedReason",
    "WorkspaceScope",
    "WorkspaceSelectorError",
    "WorkspaceSuffixCollision",
    "command_argument",
    "CORPUS_UNRESOLVED_CODE",
    "display_label",
    "resolve_request_scope",
    "resolve_selector",
    "selector_argument",
    "unresolved_notice",
    "workspace_at_root",
    "workspace_owning_path",
    "workspaces_under_root",
]
