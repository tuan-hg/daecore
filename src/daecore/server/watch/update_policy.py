"""Whether automatic updates may run now, and under which settings."""
from __future__ import annotations

from daecore import exception_text
from daecore.config import Config
from daecore.relay_support.diagnostics import stderr_note
from daecore.server.watch import event_log

# The pending refresh or restart last recorded as staged. Coverage retries ask
# again every few seconds while it waits, so each pending state is recorded once.
_STAGED_ACTION: str | None = None


def automatic_sync_state() -> tuple[bool | None, str | None]:
    """Resolve the installation policy without hiding an unreadable state."""
    from daecore.daemon.sync_policy import SyncPolicyError, read_sync_policy

    try:
        return read_sync_policy().automatic, None
    except SyncPolicyError as exc:
        return None, str(exc)


def automatic_sync_enabled() -> bool:
    """Fail closed at mutation gates; health uses ``automatic_sync_state``."""
    enabled, _error = automatic_sync_state()
    return enabled is True


def pause_retains_corpus_work(pause) -> bool:
    """Retain events only when repairing policy will not rescan the corpus.

    Configuration pauses can clear after a byte-only repair, so events seen
    while they hold must remain queued. Other pause owners require an
    authoritative sync or refresh that inventories the workspace and already
    covers those paths; retaining them would create a pointless retry loop.
    """
    return str(getattr(pause, 'reason', '')).startswith('global_config_')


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
    from daecore.server.watch.change_queue import QueueOutcome

    try:
        from daecore.enablement import sentinel_state

        state = sentinel_state(scope='user')
    except Exception:  # noqa: BLE001 - an unreadable kill switch reads as indeterminate
        state = 'indeterminate'
    return QueueOutcome.DROP if state == 'disabled' else QueueOutcome.DEFER


def pause_corpus_updates(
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
        event_log.update_failed(scope, f'corpus pause latch failed: {exception_text.reason(exc)}')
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
            event_log.append_reindex_event({
                'kind': 'config_rebuild_staged',
                'scope': '*',
                'required_action': action,
            })
        return None
    _STAGED_ACTION = None

    from daecore.config import project_corpus_plane

    return project_corpus_plane(config, requested)
