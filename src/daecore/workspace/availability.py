"""Durable workspace availability, independent of content synchronization.

Only an observed absence on the original accessible storage can start expiry.
An outage hides corpus but grants no removal authority. A successful return
clears expiry and requires a scoped publication before corpus serves again.
"""
from __future__ import annotations

from dataclasses import replace

from daecore.workspace.config_transaction import replace_workspace_if_current
from daecore.workspace.filesystem import RootObservation
from daecore.workspace.registry import WorkspaceEntry

MISSING_GRACE_SECONDS = 7 * 24 * 60 * 60


def status_rows(registry) -> tuple[dict, ...]:
    """Metadata-only inventory; status never probes or changes workspace state."""
    return tuple({
        'workspace_id': entry.workspace_id, 'name': entry.display_name,
        'root': entry.root_path, 'disabled': entry.disabled,
        'availability': entry.availability,
        'missing_since': entry.missing_since or None,
        'removal_eligible_after': (entry.missing_since + MISSING_GRACE_SECONDS
                                 if entry.missing_since and not entry.disabled else None),
    } for entry in registry.workspaces)


def next_missing_since(missing_since: float, observation: RootObservation, *, now: float,
                       paused: bool = False) -> float:
    """When absence began: only a confirmed absence starts it, and an outage leaves it."""
    if observation.state in {'present', 'replaced'}:
        return 0.0
    if observation.state == 'missing' and not paused and not missing_since:
        return now
    return missing_since


def absence_expired(missing_since: float, observation: RootObservation, *, now: float) -> bool:
    """Expiry always needs this pass's positive absence proof, never a cached error."""
    return (observation.state == 'missing' and missing_since > 0
            and now >= missing_since + MISSING_GRACE_SECONDS)


def observed_entry(entry: WorkspaceEntry, observation: RootObservation, *, now: float) -> WorkspaceEntry:
    """Pure transition; callers compare the sampled entry again before writing."""
    if entry.availability == 'removing' and not entry.missing_since:
        return entry
    missing_since = next_missing_since(0.0 if entry.disabled else entry.missing_since, observation,
                                       now=now, paused=entry.disabled)
    identity = entry.root_identity
    if observation.state == 'present':
        from daecore.workspace.identity import root_key

        if identity and observation.identity != identity:
            raise ValueError('a different directory cannot inherit workspace registration')
        identity = observation.identity
        availability = (
            'available' if entry.availability == 'available'
            and root_key(observation.path) == root_key(entry.root_path) else 'catchup'
        )
    elif observation.state == 'missing':
        availability = 'removing' if entry.availability == 'removing' else 'missing'
    elif observation.state == 'replaced':
        availability = 'inaccessible'
    else:
        availability = 'removing' if entry.availability == 'removing' else 'inaccessible'
    updated = replace(
        entry, availability=availability, missing_since=missing_since,
        root_identity=identity,
    )
    if updated == entry:
        return entry
    return replace(updated, availability_revision=entry.availability_revision + 1)


def record_observation(entry: WorkspaceEntry, observation: RootObservation, *, now: float) -> WorkspaceEntry | None:
    updated = observed_entry(entry, observation, now=now)
    if updated == entry:
        return entry
    return updated if replace_workspace_if_current(entry, updated) else None


def removal_due(entry: WorkspaceEntry, observation: RootObservation, *, now: float) -> bool:
    return (not entry.disabled and entry.availability == 'missing'
            and absence_expired(entry.missing_since, observation, now=now))


def mark_caught_up(entry: WorkspaceEntry) -> bool:
    """Open only the exact root/revision whose corpus was successfully published."""
    from daecore.workspace.registry import load_registry

    if entry.disabled or entry.availability != 'catchup':
        return (entry.availability == 'available' and not entry.disabled
                and load_registry().get(entry.workspace_id) == entry)
    ready = replace(
        entry, availability='available', missing_since=0.0,
        availability_revision=entry.availability_revision + 1,
    )
    if replace_workspace_if_current(entry, ready):
        return True
    return load_registry().get(entry.workspace_id) == ready


def finish_catchup(entry: WorkspaceEntry, result: dict) -> None:
    """Open the published workspace, or report the newer registration that still needs catch-up."""
    if not mark_caught_up(entry):
        result.setdefault('unavailable_workspaces', {})[entry.workspace_id] = (
            'availability changed after publication; catch-up remains pending'
        )


def left_out(entry: WorkspaceEntry, observation: RootObservation) -> str | None:
    """Why a build leaves this workspace as it is, or None when it can read the folder where it is registered.

    ``entry`` is the registration as ``observed_entry`` gives it for the observation.
    """
    from daecore.workspace.identity import root_key

    if observation.state != 'present':
        return observation.state
    if entry.availability == 'removing':
        return 'removing'
    return 'moved' if root_key(observation.path) != root_key(entry.root_path) else None


def left_out_now(entries) -> dict[str, str]:
    """The workspaces a build would leave as they are now, each with ``left_out``'s reason. Nothing is recorded."""
    import time

    from daecore.workspace.probes import probe_workspaces

    samples, now = probe_workspaces(entries), time.time()
    reasons = {entry.workspace_id: left_out(observed_entry(entry, samples[entry.workspace_id], now=now),
                                            samples[entry.workspace_id]) for entry in entries}
    return {key: reason for key, reason in reasons.items() if reason}


def prepare_refresh(registry, workspace_ids=None, *, persist: bool = True):
    """Probe only requested roots; publish exclusions before any source walk.

    A discovered move stays excluded until the relocation transaction changes
    its registered path. Configuration errors and concurrent registration
    changes are errors, never permission to drop a workspace from a build.
    Fenced restore and transfer publication use read-only observations because
    they own the index but must preserve the destination's configuration.
    """
    import time

    from daecore.workspace.probes import probe_workspaces
    from daecore.workspace.registry import load_registry

    live = load_registry()
    if not live.same_registrations(registry):
        raise ValueError('workspace registration changed before refresh; retry the refresh')
    registry = live
    entries = tuple(entry for entry in registry.enabled_workspaces()
                    if workspace_ids is None or entry.workspace_id in workspace_ids)
    samples = probe_workspaces(entries)
    excluded = {}
    updated_entries = {}
    for entry in entries:
        sample = samples[entry.workspace_id]
        updated = (record_observation(entry, sample, now=time.time()) if persist
                   else observed_entry(entry, sample, now=time.time()))
        if updated is None:
            # A daemon observation can win this comparison while the helper
            # runs. Defer this root, not every healthy root in the refresh.
            excluded[entry.workspace_id] = 'workspace observation changed; retry this workspace'
            continue
        updated_entries[entry.workspace_id] = updated if persist else entry
        if left_out(updated, sample):
            excluded[entry.workspace_id] = sample.detail or updated.availability
    live = load_registry()
    if not live.same_registrations(registry):
        raise ValueError('workspace registration changed during refresh preflight; retry the refresh')
    for workspace_id, expected in updated_entries.items():
        if live.get(workspace_id) != expected:
            excluded[workspace_id] = 'workspace observation changed; retry this workspace'
    return live, excluded


class RemovalDeferred(RuntimeError):
    """The sampled registration changed or an automatic absence is unproven."""


def request_removal(entry, *, automatic: bool = False, recover: bool = True):
    """Durably fence one exact registration; explicit removal cancels any timer."""
    if automatic and (entry.disabled or entry.availability != 'missing' or not entry.missing_since):
        raise RemovalDeferred('workspace is no longer eligible for automatic removal')
    if entry.availability == 'removing' and not entry.missing_since:
        return entry
    pending = replace(
        entry, availability='removing', missing_since=entry.missing_since if automatic else 0.0,
        availability_revision=entry.availability_revision + 1,
    )
    if not replace_workspace_if_current(entry, pending, recover=recover):
        raise RemovalDeferred('workspace changed before removal was admitted')
    return pending


def cancel_removal(entry: WorkspaceEntry) -> bool:
    """Cancel a still-pending intent; reopening corpus requires a fresh build.

    Metadata publication holds this same writer lock. Cancellation either wins
    before it, or observes the already-removed registration and refuses.
    """
    if entry.availability != 'removing':
        return False
    if not replace_workspace_if_current(entry, replace(
        entry, availability='catchup', missing_since=0.0,
        availability_revision=entry.availability_revision + 1,
    )):
        raise RemovalDeferred('workspace changed before pending removal could be cancelled')
    return True
