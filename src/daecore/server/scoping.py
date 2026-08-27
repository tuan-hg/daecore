"""Workspace scoping for the MCP server's recall and memory surfaces.

Resolves WHERE a request's corpus reads are scoped. The answer comes from the
request itself — the working directory its transport stamped, or a selector the
caller passed — and from nowhere else. There is no installation-wide current
workspace, so two hosts talking to one daemon from two checkouts stay
independently scoped no matter which arrives first, retries, or reconnects.

Store-owned memory is installation-global under every corpus selection. A
workspace on a memory record is provenance, never containment and never ranking
evidence.

Singleton accessors (`_get_config`, `_get_searcher`, ...) and sibling scoping
helpers resolve through `daecore.server` at call time, so test-side assignments
patch the live binding these functions observe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from daecore import envconf
from daecore.workspace.scope import WorkspaceScope


@dataclass(frozen=True)
class CorpusWorkspaceSelection:
    """Discriminated corpus-membership selection.

    ``merged`` deliberately has no row-id filter, ``pinned`` carries one or
    more registry ids, and ``unresolved`` deliberately maps to an empty
    allow-set and keeps the reason it could not resolve. Keeping the state
    explicit prevents an empty selection from being mistaken for the merged
    corpus by a falsey check.
    """

    state: Literal['merged', 'pinned', 'unresolved']
    workspace_ids: tuple[str, ...] = ()
    reason: str | None = None
    # Named only when the reason is about one workspace in particular (a
    # disabled workspace the request landed inside), so the notice can say
    # which one to enable.
    display_name: str | None = None

    def __post_init__(self) -> None:
        if self.state == 'pinned' and not self.workspace_ids:
            raise ValueError('a pinned corpus selection requires workspace ids')
        if self.state != 'pinned' and self.workspace_ids:
            raise ValueError(f'{self.state} corpus selection cannot carry ids')
        if self.state != 'unresolved' and self.reason is not None:
            raise ValueError(f'{self.state} corpus selection cannot carry a reason')
        if self.state != 'unresolved' and self.display_name is not None:
            raise ValueError(f'{self.state} corpus selection cannot carry a name')

    @classmethod
    def merged(cls) -> CorpusWorkspaceSelection:
        return cls('merged')

    @classmethod
    def pinned(cls, *workspace_ids: str) -> CorpusWorkspaceSelection:
        return cls('pinned', tuple(workspace_ids))

    @classmethod
    def unresolved(
        cls, reason: str | None = None, display_name: str | None = None,
    ) -> CorpusWorkspaceSelection:
        return cls('unresolved', (), reason or 'no_request_root', display_name)


def _load_registry_or_none():
    from daecore.workspace.registry import load_registry_cached

    try:
        return load_registry_cached()
    except (OSError, ValueError):
        return None


def _resolve_request_workspace(cwd: str | None = None) -> WorkspaceScope:
    """The workspace this request belongs to, as a typed outcome.

    ``cwd`` is the working directory the transport stamped on the request
    (``params._meta.cwd`` for MCP, the process directory for a CLI call). A
    directory inside a registered root resolves to that workspace, deepest root
    first, so a call issued from a subdirectory still resolves. Anything else —
    absent, unreadable, outside every registered root, or inside a disabled
    workspace — is unresolved, and says which.

    Nothing else is consulted. A request that carries no usable root evidence
    is honestly unresolved rather than borrowed from another request, from the
    daemon's own directory, or from whatever was scoped last.
    """
    from daecore.workspace.scope import resolve_request_scope

    return resolve_request_scope(_load_registry_or_none(), cwd)


def _workspace_rowids_for(workspace_ids, config):
    """Corpus-channel workspace filter: translate a workspace-id selection into a
    rowid allow-set, or None for no narrowing.

    Confined to the corpus channel — NEVER applied to generated/imported
    memory, where workspace ids are attribution only. Returns None only for an
    explicit merged-corpus selection.
    """
    if isinstance(workspace_ids, CorpusWorkspaceSelection):
        if workspace_ids.state == 'merged':
            return None
        if workspace_ids.state == 'unresolved':
            return set()
        ids = workspace_ids.workspace_ids
    else:
        # Lower-level callers that pass raw ids are accepted; importantly, an
        # empty tuple means EMPTY, never merged.
        if workspace_ids is None:
            return None
        ids = tuple(workspace_ids)
        if not ids:
            return set()
    import daecore.server as _s
    return _s._get_searcher()._rowids_for_workspace(ids)


def _resolve_workspace_ids(config, workspaces, *, cwd=None) -> CorpusWorkspaceSelection:
    """Resolve ``workspaces=`` to an explicit corpus-membership state.

    OMITTED (``workspaces is None``) follows the configured posture. The default
    ``active`` posture pins the workspace this request resolved to; when the
    request resolves to none it returns ``unresolved`` (empty corpus) carrying
    the reason, never merged.

    EXPLICIT selectors FAIL LOUD (raise ValueError) when they cannot resolve to
    a real workspace, rather than silently WIDENING to the merged corpus (a
    least-surprise and cross-workspace-disclosure trap: a typo, a case
    mismatch, or a name that matches two checkouts would otherwise turn a
    scoped recall into an all-workspace one) or silently returning nothing:

      * ``all`` / ``*`` -> merged, explicit.
      * ``active`` / ``current`` -> the workspace THIS request resolved to;
        raises when the request resolved to none. The word names the request's
        own workspace and nothing persisted.
      * comma-separated ids, qualified names, or unique display names -> those
        ids; RAISES if ANY token is unknown, disabled, or ambiguous, so the bad
        token surfaces instead of degrading the scope.
    """
    import daecore.server as _s
    from daecore.workspace.scope import (
        WorkspaceSelectorError,
        resolve_selector,
    )

    def _merged_selection() -> CorpusWorkspaceSelection:
        """Merged corpus, narrowed to the enabled membership when any
        workspace is disabled.

        Applies identically to the per-call 'all' selector and the
        configured merged posture — a disabled workspace must not exist for
        recall under either spelling. Pure `merged` remains the fast path
        when nothing is disabled. (Migration-era unattributed rows are
        excluded in the narrowed state, consistent with their exclusion
        under every other pin.)
        """
        registry = _load_registry_or_none()
        if registry is None:
            return CorpusWorkspaceSelection.unresolved('registry_unreadable')
        disabled = (
            registry.disabled_workspaces()
        )
        if not disabled:
            return CorpusWorkspaceSelection.merged()
        enabled = registry.enabled_workspaces()
        if not enabled:
            return CorpusWorkspaceSelection.unresolved('workspace_disabled')
        return CorpusWorkspaceSelection.pinned(
            *(w.workspace_id for w in enabled)
        )

    if workspaces is None:
        # Fallback mirrors the shipped CrossWorkspaceConfig.default ('active');
        # unreachable for a schema-built Config (cross_workspace is never None),
        # but a hand-built mock must not silently restore a merged default.
        posture = getattr(getattr(config, 'cross_workspace', None), 'default', 'active')
        if posture == 'active':
            scope = _s._resolve_request_workspace(cwd)
            if scope.resolved:
                return CorpusWorkspaceSelection.pinned(scope.workspace_id)
            return CorpusWorkspaceSelection.unresolved(
                scope.reason, scope.display_name,
            )
        # Configured merged postures ('global'/'all') narrow exactly like the
        # per-call 'all' selector; a narrowed (pinned) result deliberately
        # disables the global posture's soft local boost downstream, which
        # keys on the 'merged' state.
        return _merged_selection()

    token = str(workspaces).strip().lower()
    if not token or not [part for part in token.split(',') if part.strip()]:
        raise ValueError(
            "workspaces= is blank; omit it for the strict default or use "
            "workspaces='all' for an explicitly merged corpus."
        )
    if token in ('all', '*'):
        return _merged_selection()
    if token in ('active', 'current'):
        scope = _s._resolve_request_workspace(cwd)
        if not scope.resolved:
            raise ValueError(
                f"workspaces='{token}' names this request's own workspace, but "
                f"{scope.explain()}. Name a workspace explicitly, or use "
                "workspaces='all' for an explicitly merged corpus."
            )
        return CorpusWorkspaceSelection.pinned(scope.workspace_id)

    registry = _load_registry_or_none()
    if registry is None:
        raise ValueError(
            f"workspaces={workspaces!r} requested but the workspace registry "
            "could not be read; run `daecore doctor`"
        )
    if not registry.workspaces:
        raise ValueError(
            f"workspaces={workspaces!r} requested but no workspaces are "
            "registered. Run `daecore absorb <path>`, or use "
            "workspaces='all' for an explicitly merged corpus."
        )
    ids: list[str] = []
    unknown: list[str] = []
    disabled_tokens: list[str] = []
    for raw in str(workspaces).split(','):
        tok = raw.strip()
        if not tok:
            continue
        try:
            entry = resolve_selector(registry, tok)
        except WorkspaceSelectorError as exc:
            # Ambiguity and suffix collisions are integrity conditions with
            # their own copyable guidance; they must not degrade into the
            # generic unknown-token list.
            from daecore.workspace.scope import (
                AmbiguousWorkspaceError,
                WorkspaceSuffixCollision,
            )

            if isinstance(exc, AmbiguousWorkspaceError | WorkspaceSuffixCollision):
                raise ValueError(str(exc)) from exc
            unknown.append(tok)
            continue
        if entry.disabled:
            # Explicitly naming a disabled workspace fails the whole selection
            # (like an unknown token): silently returning zero rows for it
            # would misreport an operator-off workspace as empty.
            disabled_tokens.append(tok)
        else:
            ids.append(entry.workspace_id)
    if unknown:
        from daecore.workspace.scope import display_label

        available = ", ".join(
            display_label(w, registry) for w in registry.workspaces
        )
        raise ValueError(
            f"unknown workspace(s) {unknown}: not in the registry. "
            f"Registered: {available}. Use workspaces='all' to merge them."
        )
    if disabled_tokens:
        raise ValueError(
            f"workspace(s) {disabled_tokens} are disabled — enable with "
            f"`daecore enable <workspace>` or remove them from the selection."
        )
    return CorpusWorkspaceSelection.pinned(*ids)


def _resolve_scoping(config, workspaces, *, cwd=None):
    """Resolve recall into corpus membership and optional global-corpus prior.

    ``cwd`` is the working directory the request carried. It is threaded into
    the request-workspace resolution so both strict corpus selection and the
    optional ``global``-posture local boost track the workspace this request
    belongs to.

    Exactly ONE of the workspace channels is ever populated — the two mechanisms
    are mutually exclusive (asserted below):

      * ``corpus_selection`` — discriminated corpus membership: a pinned
        workspace set, an explicit merged corpus, or an unresolved empty
        corpus. Explicit invalid selectors fail loudly.
      * ``local_ws`` — SOFT ranking prior (the ``global`` default posture, bare
        recall only): the request's workspace as a boost hint, NOT a filter.
        Threaded as ``local_workspace_ids``. ``foreign_floor`` is the dense floor
        a foreign row must clear; ``None`` means "pure relevance, floor OFF".

    The ``global`` posture is three-way:
      * request resolves        -> ``(None, (ws,), <env floor>)`` — boost + floor
      * request does not resolve-> ``(None, None, None)`` — pure relevance, floor OFF
      * any explicit selector / ``all`` -> handled by `_resolve_workspace_ids`
        (hard or None); the soft channel stays off.
    """
    corpus_selection = _resolve_workspace_ids(config, workspaces, cwd=cwd)

    local_ws = None
    foreign_floor = None
    posture = getattr(
        getattr(config, 'cross_workspace', None), 'default', 'active'
    )
    # Soft boost is ONLY the bare-recall `global` posture. An explicit
    # `workspaces=` selector is always hard isolation or pure-`all` — never
    # boosted (the caller asked for a specific scope, honor it literally).
    if workspaces is None and posture == 'global' and corpus_selection.state == 'merged':
        import daecore.server as _s
        scope = _s._resolve_request_workspace(cwd)
        if scope.resolved:
            local_ws = (scope.workspace_id,)
            foreign_floor = envconf.get('DAECORE_RECALL_FOREIGN_FLOOR')

    # Mutual exclusivity is a fail-closed guard: a populated hard selection must
    # never coexist with a soft boost, or a row that should be hard-isolated could
    # be admitted via the soft path. A hard `raise` (not `assert`, which `-O`
    # strips) keeps the guard live in optimized runtimes.
    if corpus_selection.state != 'merged' and local_ws:
        raise RuntimeError(
            "scoping resolved BOTH a hard isolation set and a soft boost set — "
            "refusing to recall (would risk a cross-workspace leak)"
        )
    return corpus_selection, local_ws, foreign_floor
