"""Workspace policy, source routing and bounded recovery descriptions for live updates."""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path

from daecore import exception_text, file_probe
from daecore.config import Config
from daecore.filesystem_walk import logical_relative_path
from daecore.ignore_policy import WorkspaceIgnore
from daecore.relay_support.diagnostics import stderr_note
from daecore.server import watch_events

# The pending refresh or restart last recorded as staged. Coverage retries ask
# again every few seconds while it waits, so each pending state is recorded once.
_STAGED_ACTION: str | None = None

# Ignore rules per workspace root and pattern tuple, kept until an ignore file
# of that workspace changes.
_IGNORE_RULES_LIMIT = 64
_ignore_rules_lock = threading.Lock()
_ignore_rules: dict[tuple[str, tuple[str, ...]], WorkspaceIgnore] = {}


def _pause_retains_corpus_work(pause) -> bool:
    """Retain events only when repairing policy will not rescan the corpus.

    Configuration pauses can clear after a byte-only repair, so events seen
    while they hold must remain queued. Other pause owners require an
    authoritative sync or refresh that inventories the workspace and already
    covers those paths; retaining them would create a pointless retry loop.
    """
    return str(getattr(pause, 'reason', '')).startswith('global_config_')


def _automatic_sync_state() -> tuple[bool | None, str | None]:
    """Resolve the installation policy without hiding an unreadable state."""
    from daecore.daemon.sync_policy import SyncPolicyError, read_sync_policy

    try:
        return read_sync_policy().automatic, None
    except SyncPolicyError as exc:
        return None, str(exc)


def _automatic_sync_enabled() -> bool:
    """Fail closed at mutation gates; health uses ``_automatic_sync_state``."""
    enabled, _error = _automatic_sync_state()
    return enabled is True


@dataclass(frozen=True)
class _CorpusRecoveryRequest:
    """A narrowed retry after one authoritative workspace inventory.

    ``retried`` is the subset of ``paths`` that already failed in the
    previous authoritative pass. The give-up rule keys on it: a path is
    dropped only after failing TWO consecutive passes, so a concurrent
    event merged into ``paths`` mid-recovery (which has failed at most
    once) is never discarded on its first transient failure — and a busy
    workspace's merged-path progress cannot postpone giving up on a
    genuinely bad file until the scope's bounded attempts exhaust.
    """

    config: Config
    paths: tuple[Path, ...]
    inventory_count: int
    retried: tuple[Path, ...] = ()


def _report_discovery_owns_path(config: Config, rel_path: str) -> bool:
    """Return whether the current discovery receipt owns an existing path."""

    report = getattr(config, "admission_report", None)
    if report is None:
        return False
    if any(
        getattr(item, "rel_path", None) == rel_path
        for item in (*report.admitted, *report.rejected)
    ):
        return True
    return any(
        getattr(item, "rel_path", None) == rel_path
        and getattr(item, "reason", "") != "covered by declared source"
        for item in report.walker_excluded
    )


def _stored_corpus_route(config: Config, rel_path: str) -> str | None:
    """Recover ownership for a deleted path from the sealed ingestion report."""

    workspace_id = str(getattr(config, "workspace_id", "") or "")
    if not workspace_id:
        return None
    from daecore.storage.index import connections, ingestion_reports
    from daecore.storage.index.generations import index_exists

    if not index_exists(Path(config.index_path)):
        return None

    conn = None
    try:
        conn = connections.open_db_readonly(config.index_path, allow_wal=True, require_current_schema=True)
        entries = ingestion_reports.read_ingestion_report_entries(
            conn,
            workspace_id=workspace_id,
            entry_kind="parser",
            source_path=rel_path,
        )
    except Exception:  # noqa: BLE001 - delete routing falls back to policy evidence
        return None
    finally:
        if conn is not None:
            conn.close()
    origins = {entry.origin for entry in entries}
    if "declared" in origins:
        return "declared"
    if "discovered" in origins:
        return "discovered"
    return None


def _config_ignore_rules(config: Config) -> WorkspaceIgnore:
    """The served config's ignore rules: repository ignore files, then its patterns.

    Every filesystem event is routed through these rules, so one instance per
    workspace root keeps the ignore files it has read until
    `forget_ignore_rules` drops it after one of them changes.
    """
    patterns = tuple(getattr(config, 'ignore_patterns', ()))
    key = (_root_key(config.repo_root), patterns)
    with _ignore_rules_lock:
        rules = _ignore_rules.get(key)
        if rules is None:
            if len(_ignore_rules) >= _IGNORE_RULES_LIMIT:
                _ignore_rules.clear()
            rules = _ignore_rules[key] = WorkspaceIgnore(Path(config.repo_root), patterns)
    return rules


def forget_ignore_rules(root: Path) -> None:
    """Drop the cached rules of the workspace at ``root``; the next event reads them again."""
    key = _root_key(root)
    with _ignore_rules_lock:
        for cached in [cached for cached in _ignore_rules if cached[0] == key]:
            del _ignore_rules[cached]


def is_ignore_file_event(path: Path) -> bool:
    """Whether ``path`` is a `.gitignore` or a repository's `.git/info/exclude`."""
    if os.path.normcase(path.name) == '.gitignore':
        return True
    parent = path.parent
    return (
        os.path.normcase(path.name) == 'exclude'
        and os.path.normcase(parent.name) == 'info'
        and os.path.normcase(parent.parent.name) == '.git'
    )


def ignore_file_matters(config: Config, path: Path) -> bool:
    """Whether a changed ignore file can change what discovery offers.

    A `.gitignore` inside a folder discovery never enters cannot; the
    repository's `info/exclude` always can.
    """
    if os.path.normcase(path.name) != '.gitignore':
        return True
    folder = logical_relative_path(path.parent, config.repo_root)
    if folder in ('', '.'):
        return True
    return not _config_ignore_rules(config).is_ignored(folder, is_dir=True)


def _root_key(root) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(root)))


def corpus_event_route(config: Config, abs_path: Path) -> str | None:
    """Choose declared or discovery ownership for one filesystem event.

    Declared ownership is checked before ignore policy: declared sources
    are authoritative allowlists and index THROUGH ignore patterns; the
    policy governs only discovery candidacy.
    """

    from daecore.retrieval.build.source import normalize_source_path
    from daecore.retrieval.delta import matching_source

    try:
        rel_path = normalize_source_path(abs_path, Path(config.repo_root))
    except (OSError, ValueError):
        return None

    if file_probe.path_is_file(abs_path):
        match = matching_source(config, abs_path)
        if match is not None:
            source, _source_path = match
            return "discovered" if source.origin == "discovered" else "declared"

    ignore_rules = _config_ignore_rules(config)
    if ignore_rules.is_ignored(rel_path):
        return None
    if _report_discovery_owns_path(config, rel_path):
        return "discovered"
    stored_route = _stored_corpus_route(config, rel_path)
    if stored_route is not None:
        return stored_route
    if getattr(config, "admission_report", None) is None or not file_probe.path_is_file(abs_path):
        return None

    from daecore.admission.discovery import consider_discovery_file

    candidate, _exclusion = consider_discovery_file(
        Path(config.repo_root), abs_path, ignore_rules=ignore_rules,
    )
    return "discovered" if candidate is not None else None


def _corpus_event_is_ignored(config: Config, abs_path: Path) -> bool:
    """True when a deleted path matches ignore rules, so no delete is routed for it."""

    try:
        rel_path = logical_relative_path(abs_path, config.repo_root)
    except (OSError, ValueError):
        return False
    return _config_ignore_rules(config).is_ignored(rel_path)


def _latch_corpus_pause_guarded(
    *, scope: str, reason: str, detail: str, required_action: str,
) -> bool | None:
    """Latch a durable pause; ``None`` means the latch itself failed.

    The latch performs a strict state read plus an atomic write, and either
    raises ``OSError`` (unreadable state file, full disk). That failure must
    surface as a bounded queue retry with a visible receipt, never as an
    exception escaping the drain path.
    """
    from daecore.corpus_pause import latch_corpus_pause

    try:
        return latch_corpus_pause(
            scope=scope,
            reason=reason,
            detail=detail,
            required_action=required_action,
        )
    except OSError as exc:
        stderr_note(
            f"daecore live-reindex: could not persist watcher pause ({exc})"
        )
        watch_events.append_reindex_event({
            'kind': 'error',
            'source_path': scope,
            'inserted': 0,
            'deleted': 0,
            'unchanged': 0,
            'chunk_count': 0,
            'error': f'corpus pause latch failed: {exception_text.reason(exc)}',
        })
        return None


def automatic_corpus_config(config: Config, registry) -> Config | None:
    """Resolve the latest corpus plane while preserving staged runtime planes.

    The daemon singleton is intentionally process-stable.  Automatic policy
    builds still need the newest corpus-policy signature, but must never
    adopt a hard geometry edit or unrelated process settings.  Synthetic test
    configs carry no authority identity and retain their supplied behavior.
    """
    global _STAGED_ACTION
    if getattr(config, 'authority_geometry_hash', None) is None:
        return config

    from daecore.config import (
        config_from_authority,
        hard_refresh_required,
        load_authority_document,
        validate_authority_document,
    )

    doc = load_authority_document()
    validate_authority_document(doc, registry)
    requested = config_from_authority(doc, registry=registry)
    served_hard_pending = hard_refresh_required(requested)
    daemon_reload_pending = (
        requested.authority_geometry_hash != config.authority_geometry_hash
    )
    if served_hard_pending or daemon_reload_pending:
        action = 'daecore refresh' if served_hard_pending else 'daecore restart'
        if action != _STAGED_ACTION:
            _STAGED_ACTION = action
            watch_events.append_reindex_event({
                'kind': 'config_rebuild_staged',
                'scope': '*',
                'required_action': action,
            })
        return None
    _STAGED_ACTION = None

    from daecore.config import project_corpus_plane

    return project_corpus_plane(config, requested)


def _merge_corpus_scope_retry(retry_payload, concurrent, dirty_payload):
    """Fold concurrent edits into a narrowed corpus recovery retry.

    A concurrent full-scope dirty payload supersedes narrowing — the whole
    workspace must rescan anyway. Otherwise the retried set is the narrowed
    failed paths plus every path that changed while the recovery ran outside
    the queue lock: keeping only the narrowed set would lose those edits
    (they were consumed from the pending map), and keeping only the newest
    event's plain Config would repeat a full inventory rescan on every retry.
    """
    if dirty_payload is not None:
        return dirty_payload
    if not isinstance(retry_payload, _CorpusRecoveryRequest):
        # A plain Config retry already means a full rescan, which covers the
        # concurrent paths; the default newest-payload behavior is correct.
        return None
    merged = dict.fromkeys(retry_payload.paths)
    for key, _payload in concurrent:
        merged.setdefault(Path(key))
    return _CorpusRecoveryRequest(
        config=retry_payload.config,
        paths=tuple(merged),
        inventory_count=retry_payload.inventory_count,
        # Merged concurrent paths have not failed an authoritative pass yet;
        # only the narrowed set keeps its two-consecutive-failures standing.
        retried=retry_payload.retried,
    )


def refused_queue_outcome():
    """Drop deliberate lifecycle disables; defer temporary maintenance fences.

    Only a positively observed ``disabled`` sentinel discards the event: the
    operator turned the installation off, and dropped admission is the
    documented behavior. ``indeterminate`` (a transient sentinel read failure)
    and ``enabled`` (a maintenance fence refused admission) both DEFER — the
    work is rescheduled without consuming a bounded retry attempt, because a
    fence (a running ``daecore refresh`` can hold one for minutes) is not
    evidence of a fault and must never exhaust a scope into the terminal
    blocked state. Deferred backlog stays visible in the queue snapshot.
    """
    from daecore.server.change_queue import QueueOutcome

    try:
        from daecore.enablement import sentinel_state

        state = sentinel_state(scope='user')
    except Exception:  # noqa: BLE001 - an unreadable kill switch reads as indeterminate
        state = 'indeterminate'
    return QueueOutcome.DROP if state == 'disabled' else QueueOutcome.DEFER


def _workspace_inventory_paths(config: Config) -> list[Path]:
    """Current and formerly-indexed source paths for one registered workspace."""
    from daecore.retrieval.build.source import source_path_to_abs
    from daecore.retrieval.freshness import current_source_file_map
    from daecore.storage.index import connections

    current = current_source_file_map(config)
    # The index read is authoritative for deletions: files that vanished from
    # disk are found only here. A read failure must therefore fail the whole
    # recovery pass (the queue converts the raise into a bounded RETRY) —
    # swallowing it would narrow the rescan to surviving files and publish a
    # false `watcher_recovered` receipt while deleted chunks keep serving.
    conn = connections.open_db_readonly(config.index_path, allow_wal=True, require_current_schema=True)
    try:
        workspace_id = str(config.workspace_id or '')
        if not workspace_id:
            raise ValueError("corpus inventory requires a workspace id")
        rows = conn.execute(
            'SELECT DISTINCT source_path FROM chunks '
            'WHERE memory_id IS NULL AND workspace_id = ? '
            "AND source_path IS NOT NULL AND source_path <> ''",
            (workspace_id,),
        ).fetchall()
        indexed = {str(row['source_path']) for row in rows}
    finally:
        conn.close()
    paths = dict(current)
    for source_path in indexed - set(current):
        paths[source_path] = source_path_to_abs(config, source_path)
    return [paths[key] for key in sorted(paths)]


def is_corpus_event_candidate(path: Path) -> bool:
    """Cheap parser-surface filter before workspace, ignore, or index reads."""

    from daecore.document_formats import PARSER_DOCUMENT_SUFFIXES

    return path.suffix.lower() in PARSER_DOCUMENT_SUFFIXES


def declared_source_may_hold(config: Config, abs_path: Path) -> bool:
    """Whether a declaration of the event's workspace can select this path.

    A declaration takes files of any suffix, so a path the suffix filter drops
    still goes on to routing when it lies where a declaration can select it.
    """
    from daecore.eligibility import within_declaration

    root = Path(config.repo_root)
    return any(
        within_declaration(source.path, root, abs_path)
        for source in getattr(config, 'sources', ()) if getattr(source, 'origin', 'declared') != 'discovered'
    )


def _lexically_within_or_equal(path: str | Path, root: str | Path) -> bool:
    """Whether ``path`` is ``root`` or under it, comparing normalized absolute text without resolving links."""
    path_text = os.path.normcase(os.path.abspath(os.fspath(path)))
    root_text = os.path.normcase(os.path.abspath(os.fspath(root)))
    return path_text == root_text or path_text.startswith(root_text + os.sep)


@dataclass(frozen=True)
class _StartupSweep:
    """One boot's synthetic change sweep across every watched workspace.

    ``skipped`` counts workspaces whose index could not be read
    at all, so nothing replayed for them; ``degraded`` counts workspaces whose
    watermark or inventory could not be read, so only part of the sweep ran.
    """

    paths: tuple[Path, ...]
    workspace_count: int
    enumerated: int
    substages: dict[str, float]
    skipped: int = 0
    degraded: int = 0

