"""Workspace policy, source routing and bounded recovery descriptions for live updates."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from daecore import exception_text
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


@dataclass
class _IndexAnswer:
    """The index's last answer for one workspace: whether it walked under ``rules`` as they had consulted
    ``consulted``, when it was asked, and whether a comparison was asked for while it disagreed."""

    rules: WorkspaceIgnore
    consulted: tuple
    agrees: bool
    asked_at: float
    compared: bool = False


# An answer is trusted this long, so a walk under other rules is noticed within it; the watcher's own
# comparison of a workspace makes the next decision ask again at once.
_ANSWER_SECONDS = 5.0
_answers: dict[str, _IndexAnswer] = {}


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


def forget_index_answer(root: Path) -> None:
    """Ask the index again at the next decision for the workspace at ``root``, as after a comparison of it."""
    with _ignore_rules_lock:
        _answers.pop(_root_key(root), None)


def _index_agrees(config: Config) -> bool:
    """Whether the index last walked the workspace under the ignore rules held here for it.

    Only then does a path those rules exclude hold no passages, so a change there needs no turn and no
    comparison. Until a walk applies changed rules, such a path goes on: its turn withdraws what it held
    without reading it. An agreement is reused only for the same rules that have consulted no other ignore
    file since. A disagreement is reused for its whole time, even across new rules, and reads the rules
    again, so a walk under newer rules is agreed with next time. An index that cannot answer agrees with
    nothing.
    """
    from daecore.retrieval import applied_rules

    rules = _config_ignore_rules(config)
    consulted = rules.ignore_files()
    key = _root_key(config.repo_root)
    now = time.monotonic()
    with _ignore_rules_lock:
        held = _answers.get(key)
    if held is not None and now - held.asked_at < _ANSWER_SECONDS and (
            not held.agrees or (held.rules is rules and held.consulted == consulted)):
        return held.agrees
    try:
        agrees = applied_rules.index_walked_under(config, consulted)
    except Exception:  # noqa: BLE001 - an index that cannot answer agrees with nothing
        agrees = False
    if not agrees:
        forget_ignore_rules(Path(config.repo_root))
    with _ignore_rules_lock:
        if len(_answers) >= _IGNORE_RULES_LIMIT:
            _answers.clear()
        _answers[key] = _IndexAnswer(rules, consulted, agrees, now)
    return agrees


def _comparison_owed(config: Config) -> bool:
    """Whether a change to a folder the rules exclude asks for a comparison of the workspace.

    Only while the index disagrees, and once per disagreement: the comparison that applies the rules covers
    every folder, so later changes add nothing to it.
    """
    if _index_agrees(config):
        return False
    with _ignore_rules_lock:
        held = _answers.get(_root_key(config.repo_root))
        if held is not None:
            if held.compared:
                return False
            held.compared = True
    return True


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


def discovery_enters(config: Config, folder: str) -> bool:
    """Whether the discovery walk enters ``folder``, given relative to the workspace root.

    The walk enters every folder from the root down except an intrinsic one such as `.git`
    and one the ignore layers exclude, and none while discovery is switched off.
    """
    from daecore.eligibility import enters_intrinsic

    if not config.discovery.enabled:
        return False
    if folder in ('', '.'):
        return True
    return not (enters_intrinsic(PurePosixPath(folder).parts)
                or _config_ignore_rules(config).is_ignored(folder, is_dir=True))


def ignore_file_matters(config: Config, path: Path) -> bool:
    """Whether a changed ignore file can change what discovery offers.

    A `.gitignore` inside a folder discovery never enters cannot; the
    repository's `info/exclude` always can.
    """
    if os.path.normcase(path.name) != '.gitignore':
        return True
    return discovery_enters(config, logical_relative_path(path.parent, config.repo_root))


def file_event_matters(config: Config, file: str | Path) -> bool:
    """Whether a change to ``file``, inside the workspace, can change what the workspace holds.

    A declaration may select it, or discovery enters its folder and the ignore layers leave the
    file itself. A file inside an intrinsic folder such as `.git` never counts. Any other file
    counts unless the index agrees it last walked the workspace under these rules, because until
    then it may still hold passages. A file that cannot be judged counts.
    """
    from daecore.eligibility import enters_intrinsic

    path = Path(file)
    try:
        if declared_source_may_hold(config, path):
            return True
        relative = logical_relative_path(path, config.repo_root)
        folder = PurePosixPath(relative).parent
        if enters_intrinsic(folder.parts):
            return False
        if (discovery_enters(config, folder.as_posix())
                and not _config_ignore_rules(config).is_ignored(relative, is_dir=False)):
            return True
        return not _index_agrees(config)
    except Exception:  # noqa: BLE001 - a file that cannot be judged reaches its turn
        return True


def folder_event_matters(config: Config, folder: str | Path) -> bool:
    """Whether a change to ``folder`` can change which files the workspace takes.

    Only a folder strictly inside the workspace that no walk enters cannot: an intrinsic
    folder, or one discovery does not enter where no declaration selects anything at or
    below it. While the index disagrees that it last walked the workspace under these
    rules, the first such folder still counts, once, so a comparison applies them. A
    declaration ignores the ignore layers, so both directions count. A folder that cannot
    be judged counts, so the workspace is compared rather than a change missed.
    """
    from daecore.eligibility import enters_intrinsic, within_declaration

    root, path = Path(config.repo_root), Path(folder)
    if not _lexically_within_or_equal(path, root) or _lexically_within_or_equal(root, path):
        return True
    try:
        relative = logical_relative_path(path, root)
        if enters_intrinsic(PurePosixPath(relative).parts):
            return False
        if discovery_enters(config, relative):
            return True
        for source in getattr(config, 'sources', ()):
            if getattr(source, 'origin', 'declared') == 'discovered':
                continue
            anchor = Path(source.path).expanduser()
            if within_declaration(source.path, root, path) or within_declaration(
                    str(path), root, anchor if anchor.is_absolute() else root / anchor):
                return True
        return _comparison_owed(config)
    except Exception:  # noqa: BLE001 - a folder that cannot be judged is compared, never skipped
        return True


def _root_key(root) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(root)))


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
