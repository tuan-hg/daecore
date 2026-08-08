"""Workspace scoping for the MCP server's recall and memory surfaces.

Resolves WHERE a request's corpus reads are scoped: the active
workspace (request-cwd precedence over the persisted pointer) that stamps
`MemoryRecord.workspace_id` and drives `workspaces='active'` corpus recall,
the hard workspace-id selection / rowid allow-set for corpus narrowing,
and the soft local-boost channel of an explicitly configured `global` corpus
posture. Store-owned memory is installation-global; workspace attribution on a
memory record is provenance, not containment or ranking evidence.

Singleton accessors (`_get_config`, `_get_searcher`, ...) and sibling
scoping helpers resolve through `daecore.server` at call time, so
test-side assignments patch the live binding these functions observe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from daecore import envconf


@dataclass(frozen=True)
class CorpusWorkspaceSelection:
    """Discriminated corpus-membership selection.

    ``merged`` deliberately has no row-id filter, ``pinned`` carries one or
    more registry ids, and ``unresolved`` deliberately maps to an empty
    allow-set. Keeping the state explicit prevents an empty selection from
    being mistaken for the merged corpus by a falsey check.
    """

    state: Literal['merged', 'pinned', 'unresolved']
    workspace_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.state == 'pinned' and not self.workspace_ids:
            raise ValueError('a pinned corpus selection requires workspace ids')
        if self.state != 'pinned' and self.workspace_ids:
            raise ValueError(f'{self.state} corpus selection cannot carry ids')

    @classmethod
    def merged(cls) -> CorpusWorkspaceSelection:
        return cls('merged')

    @classmethod
    def pinned(cls, *workspace_ids: str) -> CorpusWorkspaceSelection:
        return cls('pinned', tuple(workspace_ids))

    @classmethod
    def unresolved(cls) -> CorpusWorkspaceSelection:
        return cls('unresolved')


def _resolve_active_workspace(cwd: str | None = None) -> str | None:
    """The active workspace id for strict corpus recall, or None.

    PER-REQUEST cwd precedence. The daemon is a shared
    singleton serving concurrent sessions from different repos; the persisted
    ``~/.daecore/last_active.json`` pointer is a SINGLE global slot that two
    concurrent two-repo sessions clobber. When the native-free relay stamps its
    launch cwd onto a request (``params._meta.cwd``), the active workspace is
    resolved REQUEST-SCOPED from that cwd instead of the shared pointer:

      * ``cwd`` given -> the registered workspace that CONTAINS it
        (``Registry.workspace_for_path``, longest-root-wins — the same matcher
        the live watcher uses to map a changed file back to its workspace, so a
        recall issued from a SUBDIRECTORY of the repo still resolves). A cwd
        that matches NO registered workspace falls back to the validated active
        pointer. This supports hosts launched from neutral directories without
        widening corpus access; an absent/stale pointer remains unresolved.
      * ``cwd`` absent (cold CLI path, an old relay that does not stamp, or a
        direct call) -> the persisted pointer, exactly today's behavior.

    The pointer is read FRESH on every call (never cached into the Config
    singleton — a long-lived daemon must observe a ``daecore use`` from another
    process immediately) and validated against the live registry. An unset or
    stale pointer (workspace forgotten / renamed away / registry absent)
    resolves to None, which an omitted selector maps to an empty corpus rather
    than silently widening to every workspace.

    Delegates the pointer path to the shared `registry.resolve_active_workspace`
    so the daemon recall path and the `remember` write-stamp path resolve the
    active workspace through one validated implementation. The cwd path is
    confined here: the registry-level `resolve_active_workspace()` stays
    pointer-only so the write-stamp axis is untouched.
    """
    from daecore.workspace.registry import load_registry, resolve_active_workspace

    if cwd:
        # Request-scoped cwd is preferred evidence. If it does not identify a
        # registered root, the validated pointer is the secondary source.
        try:
            registry = load_registry()
        except ValueError:
            registry = None
        if registry is None:
            return None
        entry = registry.workspace_for_path(cwd)
        if entry is not None:
            return entry.workspace_id
        # The request cwd is preferred evidence, not the only evidence. A host
        # may launch from outside every registered root; in that case use the
        # validated active pointer before declaring the corpus unresolved.
        return resolve_active_workspace()

    return resolve_active_workspace()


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
        # Lower-level callers predating the discriminated resolver are accepted
        # temporarily; importantly, an empty tuple means EMPTY, never merged.
        if workspace_ids is None:
            return None
        ids = tuple(workspace_ids)
        if not ids:
            return set()
    import daecore.server as _s
    return _s._get_searcher()._rowids_for_workspace(ids)


def _resolve_workspace_ids(config, workspaces, *, cwd=None) -> CorpusWorkspaceSelection:
    """Resolve ``workspaces=`` to an explicit corpus-membership state.

    ``cwd`` (the per-request launch directory stamped by the native-free relay)
    is threaded into the active-workspace resolution so an explicit
    ``workspaces='active'`` selector and the omitted default resolve REQUEST-SCOPED
    from the cwd rather than the shared global pointer. When
    cwd is None (cold CLI / old relay / direct call) the pointer is used,
    exactly today's behavior. An explicit active selector raises when neither
    source resolves; the omitted default returns the ``unresolved`` state.

    OMITTED (``workspaces is None``) follows the configured posture. The default
    ``active`` posture pins the request workspace, then the active pointer; if
    neither resolves it returns ``unresolved`` (empty corpus), never merged.

    EXPLICIT selectors FAIL LOUD (raise ValueError) when they cannot resolve to a
    real workspace, rather than silently WIDENING to the merged corpus (a
    least-surprise + cross-workspace-disclosure trap: a typo / case mismatch /
    stale active pointer would otherwise turn a scoped recall into an all-
    workspace one) or silently returning nothing:
      * "all" / "*" -> None (merged, explicit).
      * "active" / "current" -> the active workspace; RAISES if none is set.
      * comma-separated ids / display-names -> those ids; RAISES if ANY token is
        unknown, so the bad token surfaces instead of degrading the scope.
    """
    import daecore.server as _s
    from daecore.workspace.registry import load_registry_cached

    def _disabled_entry(workspace_id: str):
        try:
            registry = load_registry_cached()
        except ValueError:
            return None
        entry = registry.get(workspace_id) if registry is not None else None
        return entry if entry is not None and entry.disabled else None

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
        try:
            registry = load_registry_cached()
        except ValueError:
            registry = None
        disabled = (
            registry.disabled_workspaces() if registry is not None else ()
        )
        if not disabled:
            return CorpusWorkspaceSelection.merged()
        enabled = registry.enabled_workspaces()
        if not enabled:
            return CorpusWorkspaceSelection.unresolved()
        return CorpusWorkspaceSelection.pinned(
            *(w.workspace_id for w in enabled)
        )

    if workspaces is None:
        # Fallback mirrors the shipped CrossWorkspaceConfig.default ('active');
        # unreachable for a schema-built Config (cross_workspace is never None),
        # but a hand-built mock must not silently restore the pre-flip 'all'.
        posture = getattr(getattr(config, 'cross_workspace', None), 'default', 'active')
        if posture == 'active':
            active = _s._resolve_active_workspace(cwd)
            if active and _disabled_entry(active) is not None:
                # The request resolves into a DISABLED workspace: bare recall
                # returns an empty corpus channel (with the unresolved notice)
                # rather than serving evidence from a workspace the operator
                # turned off — and never widens.
                return CorpusWorkspaceSelection.unresolved()
            return (
                CorpusWorkspaceSelection.pinned(active)
                if active else CorpusWorkspaceSelection.unresolved()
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
        active = _s._resolve_active_workspace(cwd)
        if not active:
            raise ValueError(
                "workspaces='active' but no active workspace is set — run "
                "`daecore use <id>`, name explicit workspaces, or use "
                "workspaces='all' for an explicitly merged corpus."
            )
        disabled_active = _disabled_entry(active)
        if disabled_active is not None:
            raise ValueError(
                f"workspace {disabled_active.display_name!r} is disabled — "
                f"enable it with `daecore enable "
                f"{disabled_active.display_name}` or name other workspaces."
            )
        return CorpusWorkspaceSelection.pinned(active)

    try:
        registry = load_registry_cached()
    except ValueError:
        registry = None
    if registry is None or not registry.workspaces:
        raise ValueError(
            f"workspaces={workspaces!r} requested but no workspaces are "
            "registered. Run `daecore absorb <path>`, or use "
            "workspaces='all' for an explicitly merged corpus."
        )
    ids: list[str] = []
    unknown: list[str] = []
    disabled_tokens: list[str] = []
    for tok in str(workspaces).split(','):
        tok = tok.strip()
        if not tok:
            continue
        entry = registry.get(tok)
        if entry is None:
            matches = [w for w in registry.workspaces if w.display_name == tok]
            entry = matches[0] if len(matches) == 1 else None
        if entry is None:
            unknown.append(tok)
        elif entry.disabled:
            # Explicitly naming a disabled workspace fails the whole selection
            # (like an unknown token): silently returning zero rows for it
            # would misreport an operator-off workspace as empty.
            disabled_tokens.append(tok)
        else:
            ids.append(entry.workspace_id)
    if unknown:
        available = ", ".join(
            f"{w.workspace_id} ({w.display_name})" for w in registry.workspaces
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

    ``cwd`` is the per-request launch directory the native-free relay stamps
    onto the request (``params._meta.cwd``). It is threaded into the active-
    workspace resolution so both strict corpus selection and the optional
    ``global``-posture local boost track the request's actual workspace rather
    than the shared global pointer (this eliminates the concurrent
    two-repo clobber). cwd=None preserves today's pointer behavior.

    Exactly ONE of the workspace channels is ever populated — the two mechanisms
    are mutually exclusive (asserted below):

      * ``corpus_selection`` — discriminated corpus membership: a pinned
        workspace set, an explicit merged corpus, or an unresolved empty
        corpus. Explicit invalid selectors fail loudly.
      * ``local_ws`` — SOFT ranking prior (the ``global`` default posture, bare
        recall only): the active workspace as a boost hint, NOT a filter.
        Threaded as ``local_workspace_ids``. ``foreign_floor`` is the dense floor
        a foreign row must clear; ``None`` means "pure relevance, floor OFF".

    The ``global`` posture is three-way:
      * active workspace set  -> ``(None, (active,), <env floor>)`` — boost + floor
      * no active workspace   -> ``(None, None, None)`` — pure relevance, floor OFF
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
        active = _s._resolve_active_workspace(cwd)
        if active:
            local_ws = (active,)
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
