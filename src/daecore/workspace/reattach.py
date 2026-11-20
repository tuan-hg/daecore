"""Move a registered workspace to a new root without changing what it is.

A folder gets renamed, a drive letter changes, a checkout is moved to a bigger
disk. The workspace is the same workspace: same identity, same memory
attribution, same source references, same history. Only its location changed.

Filesystem identity can prove a move; matching contents or Git history cannot.
Otherwise a person must name both sides of a reattachment. The metadata journal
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
from dataclasses import asdict, dataclass
from pathlib import Path

from daecore import file_probe
from daecore.workspace.config_transaction import _entry_from_payload, _entry_payload

SCHEMA_VERSION = 4
_RECORD_KEYS = frozenset({
    'schema_version',
    'transaction_id',
    'phase',
    'workspace_id',
    'descriptor',
    'entry_preimage',
    'entry_postimage',
    'old_root',
    'new_root',
})


def reattach_journal_path() -> Path:
    from daecore.paths import home

    return home() / 'workspace-reattach.json'


@dataclass(frozen=True)
class ReattachPlan:
    """The exact reattachment a person approved."""

    workspace_id: str
    display_name: str
    old_root: str
    new_root: str
    old_root_exists: bool
    entry_preimage: dict
    entry_postimage: dict
    provenance_note: str
    unpreserved: tuple[str, ...]


@dataclass(frozen=True)
class ReattachRecovery:
    status: str  # 'none' | 'reverted' | 'pending' | 'corrupt'
    detail: str = ''


class ReattachRefused(ValueError):
    """The proposed reattachment cannot be planned safely."""


class ReattachAlreadyAtRoot(ReattachRefused):
    """The workspace already lives at the proposed root.

    Distinguished so the CLI can treat a retry of a finished (or recovered)
    reattachment as the honest no-op it is — the same contract as repeating
    `daecore add` against an already-registered root — instead of reporting
    failure for a state the user asked for and has.
    """


def _write_record(record: dict) -> None:
    from daecore.workspace.config_transaction import _write_journal_record

    _write_journal_record(
        reattach_journal_path(),
        record,
        schema_version=SCHEMA_VERSION,
        label='reattachment',
        record_keys=_RECORD_KEYS,
    )


def _read_record() -> dict | None:
    from daecore.workspace.config_transaction import _read_journal_record

    return _read_journal_record(
        reattach_journal_path(),
        schema_version=SCHEMA_VERSION,
        label='reattachment',
        record_keys=_RECORD_KEYS,
    )


def _validate_destination(registry, entry, destination: Path, *, replacement: bool = False) -> None:
    """Intake already resolved stored roots; overlap checks need no filesystem I/O."""
    from daecore.workspace.identity import root_key
    from daecore.workspace.scope import display_label

    target = root_key(destination)
    for other in registry.workspaces:
        key = root_key(other.root_path)
        if target == key:
            if other.workspace_id == entry.workspace_id:
                if replacement:
                    continue
                raise ReattachAlreadyAtRoot(f'{display_label(entry, registry)} is already registered at {destination}')
            raise ReattachRefused(f'{destination} is already registered to {display_label(other, registry)}')
        if target.startswith(key + '/'):
            raise ReattachRefused(f'{destination} is inside {display_label(other, registry)} ({other.root_path})')
        if other.workspace_id != entry.workspace_id and key.startswith(target + '/'):
            raise ReattachRefused(f'{destination} contains registered workspaces: {display_label(other, registry)}')


def plan_reattach(registry, selector: str, new_root, *, verified_identity: str | None = None) -> ReattachPlan:
    """Resolve exactly one workspace and one destination, or refuse.

    Refuses before anything is touched when the selector names no workspace or
    several, when the destination is unusable, when it is already registered to
    another workspace, or when it sits inside one. The refusal names what to do
    instead; it never picks a candidate.
    """
    from daecore.workspace.identity import describe_root, normalize_root
    from daecore.workspace.scope import (
        WorkspaceSelectorError,
        display_label,
        resolve_selector,
        selector_argument,
    )

    if registry is None or not registry.workspaces:
        raise ReattachRefused(
            'no workspaces are registered, so none can be reattached'
        )
    try:
        entry = resolve_selector(registry, selector)
    except WorkspaceSelectorError as exc:
        raise ReattachRefused(str(exc)) from exc
    if entry.availability == 'removing' and not entry.missing_since:
        token = selector_argument(entry, registry)
        raise ReattachRefused(
            f'workspace removal is pending; run `daecore remove {token} --cancel` '
            'before reattaching it'
        )
    if entry.disabled and verified_identity is None:
        label = display_label(entry, registry)
        token = selector_argument(entry, registry)
        raise ReattachRefused(
            f'{label} is disabled; run `daecore enable {token}` before '
            'reattaching it'
        )

    try:
        destination = normalize_root(new_root) if verified_identity is None else Path(new_root)
    except (OSError, TypeError, ValueError) as exc:
        raise ReattachRefused(
            f'the new root {new_root!r} could not be resolved: {exc}'
        ) from exc
    if verified_identity is None and not file_probe.path_is_dir(destination):
        raise ReattachRefused(
            f'{destination} is not an existing directory'
        )
    from daecore.workspace.filesystem import parse_root_identity, root_identity

    destination_identity = root_identity(destination) if verified_identity is None else verified_identity
    if verified_identity is not None and (
        not entry.root_identity or verified_identity != entry.root_identity
        or not all(parse_root_identity(verified_identity)[1:3])
    ):
        raise ReattachRefused('the destination is not a proven move of this workspace')

    _validate_destination(registry, entry, destination, replacement=(
        verified_identity is None and bool(entry.root_identity)
        and destination_identity != entry.root_identity
    ))

    old_root = Path(entry.root_path)

    provenance = describe_root(destination) if verified_identity is None else None
    remote = provenance.git_remote if provenance is not None else entry.git_remote
    note = (provenance.describe() or 'no git provenance') if provenance is not None else 'same filesystem directory'

    unpreserved: list[str] = []
    if entry.display_name != destination.name:
        unpreserved.append(
            f'display name becomes {destination.name!r} '
            f'(was {entry.display_name!r})'
        )
    if remote != (entry.git_remote or None):
        unpreserved.append(
            f'recorded git remote becomes {remote or "none"} '
            f'(was {entry.git_remote or "none"})'
        )

    import dataclasses

    postimage = dataclasses.replace(
        entry,
        display_name=destination.name or entry.display_name,
        root_path=str(destination),
        git_remote=remote,
        availability='catchup', missing_since=0.0, root_identity=destination_identity,
        availability_revision=entry.availability_revision + 1,
    )
    return ReattachPlan(
        workspace_id=entry.workspace_id,
        display_name=entry.display_name,
        old_root=str(old_root),
        new_root=str(destination),
        old_root_exists=file_probe.path_is_dir(old_root) if verified_identity is None else False,
        entry_preimage=_entry_payload(entry),
        entry_postimage=_entry_payload(postimage),
        provenance_note=note,
        unpreserved=tuple(unpreserved),
    )


def revalidate_plan(plan: ReattachPlan) -> str | None:
    """Confirm the approved plan still describes reality. Returns a reason.

    Checks exactly what the plan asserted rather than fencing the whole
    registry: this workspace is unchanged, and the destination is still a free
    directory outside every other workspace. Registering something unrelated
    elsewhere does not invalidate a move a person already reviewed.
    """
    from daecore.workspace.probes import probe_workspaces

    stale = _revalidate_registration(plan)
    if stale:
        return stale
    destination = _entry_from_payload(plan.entry_postimage)
    observed = probe_workspaces((destination,))[destination.workspace_id]
    from daecore.workspace.identity import root_key

    if (observed.state != 'present' or observed.identity != destination.root_identity
            or root_key(observed.path) != root_key(plan.new_root)):
        return f'{plan.new_root} is no longer the verified directory'
    return None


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
    if not workspace_entries_equivalent(entry, _entry_from_payload(plan.entry_preimage)):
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
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope
    from daecore.workspace.config_transaction import configuration_writer_locks
    from daecore.workspace.project_membership import apply_project, local_descriptor
    from daecore.workspace.registry import (
        Registry,
        load_registry,
        save_registry_unlocked,
    )

    postimage_entry = _entry_from_payload(plan.entry_postimage)
    descriptor = local_descriptor(postimage_entry)
    record = {
        'schema_version': SCHEMA_VERSION,
        'transaction_id': uuid.uuid4().hex,
        'phase': 'prepared',
        'workspace_id': plan.workspace_id,
        'descriptor': asdict(descriptor),
        'entry_preimage': plan.entry_preimage,
        'entry_postimage': plan.entry_postimage,
        'old_root': plan.old_root,
        'new_root': plan.new_root,
    }
    stale = revalidate_plan(plan)
    if stale:
        raise ReattachRefused(stale)

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        with configuration_writer_locks():
            # One reattachment at a time. The journal is a single file, so
            # starting a second one would overwrite the first's only record of
            # what it had already moved.
            if file_probe.path_exists(reattach_journal_path()):
                raise ReattachRefused(
                    'another reattachment is in progress or needs recovery; '
                    'resolve it before starting a second one'
                )
            stale = _revalidate_registration(plan)
            if stale:
                raise ReattachRefused(stale)
            current = load_registry()
            _write_record(record)
            updated = Registry(
                workspaces=tuple(
                    postimage_entry if w.workspace_id == plan.workspace_id else w
                    for w in current.workspaces
                ),
                registry_version=current.registry_version,
            )
            save_registry_unlocked(updated)
            apply_project(updated, descriptor)
            reattach_journal_path().unlink(missing_ok=True)

    # The corpus rebuild runs outside the configuration locks: it is long, it
    # opens the index, and holding a registry writer lock across it would block
    # every other workspace operation for its duration. The durable catchup
    # state now owns retry, including after process death.
    if build_corpus is None or postimage_entry.disabled:
        # The persisted catchup state now owns unfinished corpus work. This
        # releases the single metadata journal so manual sync or one disabled
        # workspace cannot prevent another verified move.
        return {'corpus_pending': True, 'workspace': plan.workspace_id}
    stats = build_corpus(plan.workspace_id)
    if stats.get('publication_incomplete'):
        return stats
    from daecore.workspace.availability import mark_caught_up

    if not mark_caught_up(postimage_entry):
        stats.setdefault('unavailable_workspaces', {})[plan.workspace_id] = (
            'availability changed after publication; catch-up remains pending'
        )
    return stats


def recover_reattach() -> ReattachRecovery:
    """Recover only root metadata; durable catchup owns unfinished indexing."""
    if not file_probe.path_exists(reattach_journal_path()):
        return ReattachRecovery('none')
    import dataclasses

    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope
    from daecore.workspace.config_transaction import configuration_writer_locks
    from daecore.workspace.registry import load_registry, save_registry_unlocked

    def matches(live, image):
        # A deployed journal may predate physical identity capture. An identity
        # it did pin must still match; observations and disable are independent.
        return dataclasses.replace(
            live, disabled=image.disabled, availability=image.availability,
            missing_since=image.missing_since,
            root_identity=live.root_identity if image.root_identity else '',
            availability_revision=image.availability_revision,
        ) == image

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION, effect=Effect.MUTATE,
    ):
        with configuration_writer_locks():
            try:
                record = _read_record()
                if record is None:
                    return ReattachRecovery('none')
                preimage = _entry_from_payload(record['entry_preimage'])
                postimage = _entry_from_payload(record['entry_postimage'])
                registry = load_registry()
            except (KeyError, OSError, TypeError, ValueError) as exc:
                return ReattachRecovery('corrupt', str(exc))
            live = registry.get(preimage.workspace_id)
            if live is None:
                return ReattachRecovery('corrupt', 'the reattached workspace is no longer registered')
            phase = record.get('phase')
            if phase not in {'prepared', 'root_moved'}:
                return ReattachRecovery('corrupt', f'unknown reattachment phase {phase!r}')
            if matches(live, preimage):
                reattach_journal_path().unlink(missing_ok=True)
                return ReattachRecovery('reverted', 'the root move did not land or was restored')
            if not matches(live, postimage):
                return ReattachRecovery('corrupt', 'the registry matches neither reattachment image')
            if live.availability == 'available':
                pending = dataclasses.replace(
                    live, availability='catchup', missing_since=0.0,
                    availability_revision=live.availability_revision + 1,
                )
                save_registry_unlocked(dataclasses.replace(
                    registry, workspaces=tuple(pending if item == live else item
                                               for item in registry.workspaces),
                ))
            from daecore.workspace.project_links import ProjectDescriptor
            from daecore.workspace.project_membership import apply_project

            descriptor = ProjectDescriptor(**record['descriptor'])
            if descriptor.original_id != live.workspace_id:
                return ReattachRecovery('corrupt', 'workspace journal names a different project descriptor')
            apply_project(load_registry(), descriptor)
            # Retire this exact journal while its writer lock is held. A slow
            # corpus build cannot later unlink another workspace's journal.
            reattach_journal_path().unlink(missing_ok=True)
    return ReattachRecovery(
        'pending', f'{live.display_name} is registered at its new root; '
        'corpus catch-up is pending — run `daecore refresh` from that folder',
    )

__all__ = [
    'ReattachAlreadyAtRoot',
    'ReattachPlan',
    'ReattachRecovery',
    'ReattachRefused',
    'plan_reattach',
    'reattach_journal_path',
    'recover_reattach',
    'revalidate_plan',
    'run_reattach',
]
