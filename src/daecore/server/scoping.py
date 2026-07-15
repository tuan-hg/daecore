"""Workspace scoping for the MCP server's recall and memory surfaces.

Resolves WHERE a request's reads and writes are scoped: the active
workspace (request-cwd precedence over the persisted pointer) that stamps
`MemoryRecord.workspace_id` and drives `workspaces='active'` corpus recall,
the hard workspace-id selection / rowid allow-set for corpus narrowing,
the soft local-boost channel of the `global` recall posture, and the
pending-write overlay's workspace filter.

Singleton accessors (`_get_config`, `_get_searcher`, ...) and sibling
scoping helpers resolve through `daecore.server` at call time, so
test-side assignments patch the live binding these functions observe.
"""
from __future__ import annotations

from daecore import envconf


def _resolve_active_workspace(cwd: str | None = None) -> str | None:
    """The active workspace id for ``scope='active'`` corpus recall, or None.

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
        that matches NO registered workspace resolves to None and does NOT fall
        back to the pointer — falling back would reintroduce the very clobber
        this fix removes (a request from an unabsorbed repo must not silently
        inherit another session's active pointer).
      * ``cwd`` absent (cold CLI path, an old relay that does not stamp, or a
        direct call) -> the persisted pointer, exactly today's behavior.

    The pointer is read FRESH on every call (never cached into the Config
    singleton — a long-lived daemon must observe a ``daecore use`` from another
    process immediately) and validated against the live registry. An unset or
    stale pointer (workspace forgotten / renamed away / registry absent)
    resolves to None, which the recall resolver treats as the all-merged
    default rather than an error.

    Delegates the pointer path to the shared `registry.resolve_active_workspace`
    so the daemon recall path and the `remember` write-stamp path resolve the
    active workspace through one validated implementation. The cwd path is
    confined here: the registry-level `resolve_active_workspace()` stays
    pointer-only so the write-stamp axis is untouched.
    """
    from daecore.workspace.registry import load_registry, resolve_active_workspace

    if cwd:
        # Request-scoped: the cwd is authoritative for THIS request. A match
        # yields its id; no match yields None (NOT the pointer — see docstring).
        try:
            registry = load_registry()
        except ValueError:
            registry = None
        if registry is None:
            return None
        entry = registry.workspace_for_path(cwd)
        return entry.workspace_id if entry is not None else None

    return resolve_active_workspace()


def _workspace_containment_filter(config, *, cwd: str | None = None) -> frozenset | None:
    """The install-wide ``[scope].mode`` containment policy as an admit-set.

    THE single construction of the workspace-attribution admit-set every
    generated-memory read surface applies (recall, brief, facet federation,
    historical resolve, salience firing). Keeping one builder keeps the policy
    from drifting per-surface:

      ``all``      -> ``None`` (no filter; the multi-workspace default)
      ``strict``   -> ``{active}``, or the EMPTY set when no workspace
                      resolves (fail closed)
      ``relaxed``  -> ``{active, None}`` (active + unattributed)

    ``cwd`` is the per-request launch directory; it takes precedence over the
    shared active pointer so a concurrent session from another repo can never
    decide this request's containment. Matching is by origin-set intersection
    (``MemoryRecord.origin_workspaces()``), so a ``None`` member admits
    unattributed records.
    """
    import daecore.server as _s

    scope_mode = getattr(getattr(config, 'scope', None), 'mode', 'all')
    if scope_mode == 'all':
        return None
    active = _s._resolve_active_workspace(cwd)
    if scope_mode == 'strict':
        return frozenset({active}) if active is not None else frozenset()
    return frozenset({active, None})


def _workspace_filter_memtable_entries(
    entries: list[dict],
    scope_mode: str,
    active_workspace_id: str | None,
) -> list[dict]:
    """Filter pending-write overlay entries by the install-wide scope mode.

    Modes (keyed on origin-workspace attribution):
      ``strict``   only entries attributed to the active workspace; with no
                   active workspace nothing matches (fail closed)
      ``relaxed``  entries attributed to the active workspace OR unattributed
      ``all``      no filtering

    Unknown modes fall back to ``relaxed``.
    """
    if scope_mode == "all":
        return entries
    result: list[dict] = []
    for entry in entries:
        entry_ws = entry.get("workspace_id") or None
        if scope_mode == "strict":
            if active_workspace_id is not None and entry_ws == active_workspace_id:
                result.append(entry)
        else:  # relaxed (default)
            if entry_ws is None or entry_ws == active_workspace_id:
                result.append(entry)
    return result


def _workspace_rowids_for(workspace_ids, config):
    """Corpus-channel workspace filter: translate a workspace-id selection into a
    rowid allow-set, or None for no narrowing.

    Confined to the corpus channel — NEVER applied to the memory/timeline
    channel, whose rows carry NULL workspace_id and are governed by their own
    scope axis. Returns None when no workspace selection is given (no
    narrowing; all workspaces are searched).
    """
    if not workspace_ids:
        return None
    import daecore.server as _s
    return _s._get_searcher()._rowids_for_workspace(tuple(workspace_ids))


def _resolve_workspace_ids(config, workspaces, *, cwd=None):
    """Map a recall ``workspaces=`` selection to a tuple of workspace_ids for the
    corpus filter, or None for "all workspaces merged" (no narrowing).

    ``cwd`` (the per-request launch directory stamped by the native-free relay)
    is threaded into the active-workspace resolution so ``scope=active`` and the
    omitted-``active``-posture path resolve the active workspace REQUEST-SCOPED
    from the cwd rather than the shared global pointer. When
    cwd is None (cold CLI / old relay / direct call) the pointer is used,
    exactly today's behavior. ``scope=active`` stays FAIL-CLOSED: it still
    raises when neither cwd nor pointer resolves to a registered workspace.

    OMITTED (``workspaces`` None/empty) -> the configured posture
    (``[recall.cross_workspace].default``): "all" -> None (merged); "active" ->
    the active workspace, or None (merged) when none is set. A BARE recall never
    errors — it falls back to the merged default.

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
    from daecore.workspace.registry import load_registry

    # Omitted -> posture default. The default path merge-falls-back so a bare
    # recall never errors; only EXPLICIT narrowing fails loud.
    if not workspaces:
        # Fallback mirrors the shipped CrossWorkspaceConfig.default ('active');
        # unreachable for a schema-built Config (cross_workspace is never None),
        # but a hand-built mock must not silently restore the pre-flip 'all'.
        posture = getattr(getattr(config, 'cross_workspace', None), 'default', 'active')
        if posture == 'active':
            active = _s._resolve_active_workspace(cwd)
            return (active,) if active else None
        return None

    token = str(workspaces).strip().lower()
    if token in ('all', '*'):
        return None
    if token in ('active', 'current'):
        active = _s._resolve_active_workspace(cwd)
        if not active:
            raise ValueError(
                "workspaces='active' but no active workspace is set — run "
                "`daecore use <id>`, name explicit workspaces, or omit "
                "workspaces= to span all workspaces."
            )
        return (active,)

    try:
        registry = load_registry()
    except ValueError:
        registry = None
    if registry is None or not registry.workspaces:
        raise ValueError(
            f"workspaces={workspaces!r} requested but no workspaces are "
            "registered. Run `daecore absorb <path>`, or omit workspaces=."
        )
    ids: list[str] = []
    unknown: list[str] = []
    for tok in str(workspaces).split(','):
        tok = tok.strip()
        if not tok:
            continue
        entry = registry.get(tok)
        if entry is None:
            matches = [w for w in registry.workspaces if w.display_name == tok]
            entry = matches[0] if len(matches) == 1 else None
        if entry is not None:
            ids.append(entry.workspace_id)
        else:
            unknown.append(tok)
    if unknown:
        available = ", ".join(
            f"{w.workspace_id} ({w.display_name})" for w in registry.workspaces
        )
        raise ValueError(
            f"unknown workspace(s) {unknown}: not in the registry. "
            f"Registered: {available}. Omit workspaces= to span all."
        )
    # Degenerate input (e.g. only commas) -> treat as omitted/merged.
    return tuple(ids) if ids else None


def _resolve_scoping(config, workspaces, *, cwd=None):
    """Resolve a recall selection into ``(hard_ws, local_ws, foreign_floor)``.

    ``cwd`` is the per-request launch directory the native-free relay stamps
    onto the request (``params._meta.cwd``). It is threaded into the active-
    workspace resolution so BOTH the hard ``scope=active`` channel and the soft
    ``global``-posture local boost track the request's actual workspace rather
    than the shared global pointer (this eliminates the concurrent
    two-repo clobber). cwd=None preserves today's pointer behavior.

    Exactly ONE of the workspace channels is ever populated — the two mechanisms
    are mutually exclusive (asserted below):

      * ``hard_ws``  — HARD isolation rowid selection (``scope=active`` /
        ``scope=<ws>``, or the ``active`` posture). Fail-closed: raises on an
        explicit-but-unresolvable selector (via `_resolve_workspace_ids`).
        Threaded as the searcher's ``workspace_rowids`` membership filter.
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
    hard_ws = _resolve_workspace_ids(config, workspaces, cwd=cwd)

    local_ws = None
    foreign_floor = None
    posture = getattr(
        getattr(config, 'cross_workspace', None), 'default', 'global'
    )
    # Soft boost is ONLY the bare-recall `global` posture. An explicit
    # `workspaces=` selector is always hard isolation or pure-`all` — never
    # boosted (the caller asked for a specific scope, honor it literally).
    if not workspaces and posture == 'global' and hard_ws is None:
        import daecore.server as _s
        active = _s._resolve_active_workspace(cwd)
        if active:
            local_ws = (active,)
            foreign_floor = envconf.get('DAECORE_RECALL_FOREIGN_FLOOR')

    # Mutual exclusivity is a fail-closed guard: a populated hard selection must
    # never coexist with a soft boost, or a row that should be hard-isolated could
    # be admitted via the soft path. A hard `raise` (not `assert`, which `-O`
    # strips) keeps the guard live in optimized runtimes.
    if hard_ws and local_ws:
        raise RuntimeError(
            "scoping resolved BOTH a hard isolation set and a soft boost set — "
            "refusing to recall (would risk a cross-workspace leak)"
        )
    return hard_ws, local_ws, foreign_floor
