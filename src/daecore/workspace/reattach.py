"""Move a registered workspace to a new root without changing what it is.

A folder gets renamed, a drive letter changes, a checkout is moved to a bigger
disk. The workspace is the same workspace: same identity, same memory
attribution, same source references, same history. Only its location changed.

Filesystem identity can prove a move; matching contents or Git history cannot.
Otherwise a person must confirm it: ``add`` asks when a folder holds the files of
a workspace whose own folder is gone. The metadata journal
hands corpus work to the durable catchup state, so manual sync and disabled
workspaces never block another relocation.

The journal (``<home>/workspace-reattach.json``) protects the metadata move.
The registry's catchup state then excludes that workspace from search until
the ordinary index builder publishes its corpus from the new location.

Identity is preserved by construction rather than by rewriting: corpus rows
address their files by a workspace-relative path under the unchanged
``workspace_id``, so a move whose content is unchanged reproduces every chunk
identity and every source reference exactly.
"""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from daecore import file_probe
from daecore.workspace.journals import JournalFormat, entry_from_payload, entry_payload

SCHEMA_VERSION = 4
_JOURNAL = JournalFormat('reattachment', SCHEMA_VERSION, frozenset({
    'schema_version',
    'transaction_id',
    'phase',
    'workspace_id',
    'descriptor',
    'entry_preimage',
    'entry_postimage',
    'old_root',
    'new_root',
}))


def reattach_journal_path() -> Path:
    from daecore.paths import home

    return home() / 'workspace-reattach.json'


@dataclass(frozen=True)
class Likeness:
    """How many of the files recorded for a workspace whose folder is gone a new folder holds, at the same paths and
    with the same sizes."""

    found: int
    held: int


@dataclass(frozen=True)
class ReattachPlan:
    """The exact reattachment a person approved."""

    workspace_id: str
    display_name: str
    old_root: str
    new_root: str
    entry_preimage: dict
    entry_postimage: dict
    unpreserved: tuple[str, ...]
    # Set when only its files suggest the move, which a person then confirms.
    likeness: Likeness | None = None


@dataclass(frozen=True)
class ReattachRecovery:
    status: str  # 'none' | 'reverted' | 'pending' | 'corrupt'
    detail: str = ''


class ReattachRefused(ValueError):
    """The proposed reattachment cannot be planned safely."""


def _write_record(record: dict) -> None:
    _JOURNAL.write(reattach_journal_path(), record)


def _validate_destination(registry, entry, destination: Path, *, replacement: bool = False) -> None:
    """Intake already resolved stored roots; overlap checks need no filesystem I/O."""
    from daecore.workspace.identity import root_key
    from daecore.workspace.scope import display_label

    in_place = replacement and root_key(entry.root_path) == root_key(destination)
    for other in registry.workspaces:
        own = other.workspace_id == entry.workspace_id
        if own and in_place:
            continue
        if overlap := _overlap(display_label(other, registry), other.root_path, destination, own=own):
            raise ReattachRefused(overlap)


def _overlap(label: str, root: str, destination: Path, *, own: bool) -> str | None:
    """How the destination collides with a registered root, if it does. ``own`` is the moving workspace's old root."""
    from daecore.workspace.identity import root_key

    key, target = root_key(root), root_key(destination)
    if target == key:
        return f'{label} is already registered at {destination}' if own else f'{destination} is already registered to {label}'
    if target.startswith(key + '/'):
        return f'{destination} is inside {label} ({root})'
    if not own and key.startswith(target + '/'):
        return f'{destination} contains registered workspaces: {label}'
    return None


def plan_reattach(registry, workspace_id: str, new_root, *, verified_identity: str | None = None) -> ReattachPlan:
    """Plan the move of one workspace to one destination, or refuse.

    Refuses before anything is touched when the workspace is not registered,
    when the destination is unusable, when it is already registered to another
    workspace, or when it sits inside one. ``verified_identity`` is the
    filesystem's proof that ``new_root`` is the workspace's own folder.
    """
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.identity import describe_root

    entry = _movable(registry, workspace_id, proven=verified_identity is not None)
    if verified_identity is None:
        destination = _destination(new_root)
        identity, remote = root_identity(destination), describe_root(destination).git_remote
    else:
        _require_proof(entry, verified_identity)
        destination, identity, remote = Path(new_root), verified_identity, entry.git_remote
    _validate_destination(registry, entry, destination, replacement=(
        bool(entry.root_identity) and identity != entry.root_identity))
    postimage = replace(
        entry,
        display_name=destination.name or entry.display_name,
        root_path=str(destination),
        git_remote=remote,
        availability='catchup', missing_since=0.0, root_identity=identity,
        availability_revision=entry.availability_revision + 1,
    )
    return ReattachPlan(
        workspace_id=entry.workspace_id,
        display_name=entry.display_name,
        old_root=str(Path(entry.root_path)),
        new_root=str(destination),
        entry_preimage=entry_payload(entry),
        entry_postimage=entry_payload(postimage),
        unpreserved=_unpreserved(entry, destination, remote),
    )


def _movable(registry, workspace_id: str, *, proven: bool):
    """The workspace's entry, unless its own state forbids a move. Only a proven move may take a disabled one."""
    from daecore.workspace.scope import display_label, selector_argument

    entry = registry.get(workspace_id)
    if entry is None:
        raise ReattachRefused('the workspace is no longer registered')
    selector = selector_argument(entry, registry)
    if entry.availability == 'removing' and not entry.missing_since:
        raise ReattachRefused(
            f'workspace removal is pending; run `daecore remove {selector} --cancel` '
            'before reattaching it'
        )
    if entry.disabled and not proven:
        raise ReattachRefused(
            f'{display_label(entry, registry)} is disabled; run `daecore enable {selector}` before '
            'reattaching it'
        )
    return entry


def _destination(new_root) -> Path:
    from daecore.workspace.identity import normalize_root

    try:
        destination = normalize_root(new_root)
    except (OSError, TypeError, ValueError) as exc:
        raise ReattachRefused(
            f'the new root {new_root!r} could not be resolved: {exc}'
        ) from exc
    if not file_probe.path_is_dir(destination):
        raise ReattachRefused(
            f'{destination} is not an existing directory'
        )
    return destination


def _require_proof(entry, identity: str) -> None:
    from daecore.workspace.filesystem import parse_root_identity

    recorded = bool(entry.root_identity) and identity == entry.root_identity
    if not (recorded and all(parse_root_identity(identity)[1:3])):
        raise ReattachRefused('the destination is not a proven move of this workspace')


def _unpreserved(entry, destination: Path, remote: str | None) -> tuple[str, ...]:
    """What the move changes about the workspace, for the person who approves it."""
    changes = []
    if entry.display_name != destination.name:
        changes.append(f'its name becomes {destination.name} (was {entry.display_name})')
    if remote != (entry.git_remote or None):
        changes.append(f'its Git remote becomes {remote or "none"} (was {entry.git_remote or "none"})')
    return tuple(changes)


def revalidate_plan(plan: ReattachPlan) -> str | None:
    """Confirm the approved plan still describes reality. Returns a reason.

    Checks exactly what the plan asserted rather than fencing the whole
    registry: this workspace is unchanged, and the destination is still a free
    directory outside every other workspace. Registering something unrelated
    elsewhere does not invalidate a move a person already reviewed.
    """
    from daecore.workspace.identity import root_key
    from daecore.workspace.probes import probe_workspaces

    if stale := _revalidate_registration(plan):
        return stale
    destination = entry_from_payload(plan.entry_postimage)
    observed = probe_workspaces((destination,))[destination.workspace_id]
    verified = observed.state == 'present' and observed.identity == destination.root_identity
    if verified and root_key(observed.path) == root_key(plan.new_root):
        return None
    return f'{plan.new_root} is no longer the verified directory'


def _revalidate_registration(plan: ReattachPlan) -> str | None:
    from daecore.workspace.registry import (
        load_registry,
        workspace_entries_equivalent,
    )

    try:
        registry = load_registry()
    except (OSError, ValueError) as exc:
        return f'workspace registry became unreadable: {exc}'
    entry = registry.get(plan.workspace_id)
    if entry is None:
        return 'the workspace is no longer registered'
    if not workspace_entries_equivalent(entry, entry_from_payload(plan.entry_preimage)):
        return 'the workspace registration changed after the plan was approved'
    destination = Path(plan.new_root)
    try:
        _validate_destination(registry, entry, destination, replacement=(
            bool(entry.root_identity)
            and plan.entry_postimage.get('root_identity') != entry.root_identity
        ))
    except ReattachRefused as exc:
        return str(exc)
    return None


def run_reattach(plan: ReattachPlan, *, build_corpus=None) -> dict:
    """Journal the root move, then optionally run the ordinary corpus builder.

    ``build_corpus(workspace_id)`` rebuilds that workspace into a fresh index
    generation and publishes it through the ordinary generation authority. It
    runs after the registry moves, because the build resolves the workspace's
    files from the registered root. Durable catchup state prevents search from
    using that workspace before the builder finishes.
    """
    from daecore.workspace.availability import finish_catchup

    postimage_entry = entry_from_payload(plan.entry_postimage)
    _move_registration(plan, postimage_entry)
    # The corpus rebuild runs outside the configuration locks: it is long, it
    # opens the index, and holding a registry writer lock across it would block
    # every other workspace operation for its duration. The durable catchup
    # state now owns retry, including after process death.
    if build_corpus is None or postimage_entry.disabled:
        return {'corpus_pending': True, 'workspace': plan.workspace_id}
    stats = build_corpus(plan.workspace_id)
    if not stats.get('publication_incomplete'):
        finish_catchup(postimage_entry, stats)
    return stats


def _move_registration(plan: ReattachPlan, moved) -> None:
    """Publish the workspace's new root. The journal ends with it, so a later build cannot hold up another move."""
    from daecore.workspace.config_transaction import configuration_change
    from daecore.workspace.project_membership import apply_project, local_descriptor
    from daecore.workspace.registry import load_registry, save_registry_unlocked
    from daecore.workspace.registry_changes import with_entry
    from daecore.workspace.settings_writes import renew_heading

    descriptor = local_descriptor(moved)
    if stale := revalidate_plan(plan):
        raise ReattachRefused(stale)
    with configuration_change():
        # One reattachment at a time. The journal is a single file, so
        # starting a second one would overwrite the first's only record of
        # what it had already moved.
        if file_probe.path_exists(reattach_journal_path()):
            raise ReattachRefused(
                'another reattachment is in progress or needs recovery; '
                'resolve it before starting a second one'
            )
        if stale := _revalidate_registration(plan):
            raise ReattachRefused(stale)
        current = load_registry()
        _write_record({
            'schema_version': SCHEMA_VERSION,
            'transaction_id': uuid.uuid4().hex,
            'phase': 'prepared',
            'workspace_id': plan.workspace_id,
            'descriptor': asdict(descriptor),
            'entry_preimage': plan.entry_preimage,
            'entry_postimage': plan.entry_postimage,
            'old_root': plan.old_root,
            'new_root': plan.new_root,
        })
        updated = with_entry(current, moved)
        save_registry_unlocked(updated)
        apply_project(updated, descriptor)
        renew_heading(entry_from_payload(plan.entry_preimage), moved)
        reattach_journal_path().unlink(missing_ok=True)


def recover_reattach() -> ReattachRecovery:
    """Recover only root metadata; durable catchup owns unfinished indexing."""
    from daecore.workspace.config_transaction import configuration_change
    from daecore.workspace.registry import load_registry

    if not file_probe.path_exists(reattach_journal_path()):
        return ReattachRecovery('none')
    with configuration_change():
        try:
            record = _JOURNAL.read(reattach_journal_path())
            if record is None:
                return ReattachRecovery('none')
            images = entry_from_payload(record['entry_preimage']), entry_from_payload(record['entry_postimage'])
            registry = load_registry()
        except (OSError, TypeError, ValueError) as exc:
            return ReattachRecovery('corrupt', str(exc))
        return _converge(record, registry, *images)


def _converge(record: dict, registry, preimage, postimage) -> ReattachRecovery:
    """Finish the move that landed, or drop the journal of one that did not."""
    live = registry.get(preimage.workspace_id)
    if live is None:
        return ReattachRecovery('corrupt', 'the reattached workspace is no longer registered')
    if record['phase'] not in {'prepared', 'root_moved'}:
        return ReattachRecovery('corrupt', f'unknown reattachment phase {record["phase"]!r}')
    if _matches(live, preimage):
        reattach_journal_path().unlink(missing_ok=True)
        return ReattachRecovery('reverted', 'the root move did not land or was restored')
    if not _matches(live, postimage):
        return ReattachRecovery('corrupt', 'the registry matches neither reattachment image')
    return _finish_landed(record, registry, live)


def _matches(live, image) -> bool:
    # A deployed journal may predate physical identity capture. An identity
    # it did pin must still match; observations and disable are independent.
    return replace(
        live, disabled=image.disabled, availability=image.availability,
        missing_since=image.missing_since,
        root_identity=live.root_identity if image.root_identity else '',
        availability_revision=image.availability_revision,
    ) == image


def _finish_landed(record: dict, registry, live) -> ReattachRecovery:
    from daecore.workspace.project_links import ProjectDescriptor
    from daecore.workspace.project_membership import apply_project
    from daecore.workspace.registry import load_registry, save_registry_unlocked
    from daecore.workspace.registry_changes import with_entry
    from daecore.workspace.settings_writes import renew_heading

    if live.availability == 'available':
        save_registry_unlocked(with_entry(registry, replace(
            live, availability='catchup', missing_since=0.0, availability_revision=live.availability_revision + 1)))
    descriptor = ProjectDescriptor(**record['descriptor'])
    if descriptor.original_id != live.workspace_id:
        return ReattachRecovery('corrupt', 'workspace journal names a different project descriptor')
    apply_project(load_registry(), descriptor)
    renew_heading(entry_from_payload(record['entry_preimage']), live)
    # Retire this exact journal while its writer lock is held. A slow
    # corpus build cannot later unlink another workspace's journal.
    reattach_journal_path().unlink(missing_ok=True)
    return ReattachRecovery(
        'pending', f'{live.display_name} is registered at its new root; '
        'corpus catch-up is pending — run `daecore refresh` from that folder',
    )


__all__ = [
    'Likeness',
    'ReattachPlan',
    'ReattachRecovery',
    'ReattachRefused',
    'plan_reattach',
    'reattach_journal_path',
    'recover_reattach',
    'revalidate_plan',
    'run_reattach',
]
