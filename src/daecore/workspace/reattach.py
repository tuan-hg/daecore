"""Move a registered workspace to a new root without changing what it is.

A folder gets renamed, a drive letter changes, a checkout is moved to a bigger
disk. The workspace is the same workspace: same identity, same memory
attribution, same source references, same history. Only its location changed.

Nothing infers that move. A new folder sharing a remote, a first commit, or a
current revision with a workspace whose old root has gone missing is not
evidence that it *is* that workspace — it is equally likely to be a second
checkout, and adopting it silently would hand one working copy's corpus to
another. Reattachment happens because a person named both sides of it.

Two durable facts change together: the registry's record of where the
workspace lives, and the corpus built from that location. They are bracketed by
a journal (``<home>/workspace-reattach.json``) so a crash between them converges
to the exact predecessor or the complete successor, never to a registry
pointing somewhere the corpus was never built from.

Identity is preserved by construction rather than by rewriting: corpus rows
address their files by a workspace-relative path under the unchanged
``workspace_id``, so a move whose content is unchanged reproduces every chunk
identity and every source reference exactly.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = 1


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
    status: str  # 'none' | 'reverted' | 'completed' | 'pending' | 'corrupt'
    detail: str = ''


class ReattachRefused(ValueError):
    """The proposed reattachment cannot be planned safely."""


class ReattachAlreadyAtRoot(ReattachRefused):
    """The workspace already lives at the proposed root.

    Distinguished so the CLI can treat a retry of a finished (or recovered)
    reattachment as the honest no-op it is — the same contract as repeating
    `daecore absorb` against an already-registered root — instead of reporting
    failure for a state the user asked for and has.
    """


def _write_record(record: dict) -> None:
    from daecore.workspace.config_transaction import _write_journal_record

    _write_journal_record(
        reattach_journal_path(),
        record,
        schema_version=SCHEMA_VERSION,
        label='reattachment',
    )


def _read_record() -> dict | None:
    from daecore.workspace.config_transaction import _read_journal_record

    return _read_journal_record(
        reattach_journal_path(),
        schema_version=SCHEMA_VERSION,
        label='reattachment',
    )


def _entry_payload(entry) -> dict:
    return {
        'workspace_id': entry.workspace_id,
        'display_name': entry.display_name,
        'root_path': entry.root_path,
        'git_remote': entry.git_remote,
        'added_at': entry.added_at,
        'disabled': bool(entry.disabled),
    }


def _entry_from_payload(payload: dict):
    from daecore.workspace.registry import WorkspaceEntry

    return WorkspaceEntry(
        workspace_id=payload['workspace_id'],
        display_name=payload['display_name'],
        root_path=payload['root_path'],
        git_remote=payload.get('git_remote'),
        added_at=payload.get('added_at') or '',
        disabled=bool(payload.get('disabled')),
    )


def plan_reattach(registry, selector: str, new_root) -> ReattachPlan:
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
        workspace_at_root,
        workspace_owning_path,
        workspaces_under_root,
    )

    if registry is None or not registry.workspaces:
        raise ReattachRefused(
            'no workspaces are registered, so none can be reattached'
        )
    try:
        entry = resolve_selector(registry, selector)
    except WorkspaceSelectorError as exc:
        raise ReattachRefused(str(exc)) from exc
    if entry.disabled:
        label = display_label(entry, registry)
        token = selector_argument(entry, registry)
        raise ReattachRefused(
            f'{label} is disabled; run `daecore enable {token}` before '
            'reattaching it'
        )

    try:
        destination = normalize_root(new_root)
    except (OSError, TypeError, ValueError) as exc:
        raise ReattachRefused(
            f'the new root {new_root!r} could not be resolved: {exc}'
        ) from exc
    if not destination.is_dir():
        raise ReattachRefused(
            f'{destination} is not an existing directory'
        )

    occupant = workspace_at_root(registry, destination)
    if occupant is not None:
        if occupant.workspace_id == entry.workspace_id:
            raise ReattachAlreadyAtRoot(
                f'{display_label(entry, registry)} is already registered at '
                f'{destination}; nothing to reattach'
            )
        raise ReattachRefused(
            f'{destination} is already registered to '
            f'{display_label(occupant, registry)}; reattach cannot move one '
            'workspace onto another'
        )
    container = workspace_owning_path(registry, destination)
    if container is not None:
        # Including the workspace's own current root: a workspace nested inside
        # a registered root is exactly what intake refuses, and reattachment
        # must not be the way around that.
        raise ReattachRefused(
            f'{destination} is inside {display_label(container, registry)} '
            f'({container.root_path}); choose a root outside it'
        )
    swallowed = tuple(
        w for w in workspaces_under_root(registry, destination)
        if w.workspace_id != entry.workspace_id
    )
    if swallowed:
        # The other direction of the same overlap: a destination that contains
        # another workspace's root would index that workspace's files a second
        # time under this identity. The workspace's OWN old root inside the
        # destination is fine — moving up to a parent replaces it.
        rows = ', '.join(
            f'{display_label(w, registry)} ({w.root_path})' for w in swallowed
        )
        raise ReattachRefused(
            f'{destination} contains registered workspaces: {rows}; a root '
            'that swallows another workspace would index its files twice'
        )

    old_root = Path(entry.root_path)

    provenance = describe_root(destination)
    note = provenance.describe() or 'no git provenance'

    unpreserved: list[str] = []
    if entry.display_name != destination.name:
        unpreserved.append(
            f'display name becomes {destination.name!r} '
            f'(was {entry.display_name!r})'
        )
    if provenance.git_remote != (entry.git_remote or None):
        unpreserved.append(
            f'recorded git remote becomes {provenance.git_remote or "none"} '
            f'(was {entry.git_remote or "none"})'
        )

    import dataclasses

    postimage = dataclasses.replace(
        entry,
        display_name=destination.name or entry.display_name,
        root_path=str(destination),
        git_remote=provenance.git_remote,
    )
    return ReattachPlan(
        workspace_id=entry.workspace_id,
        display_name=entry.display_name,
        old_root=str(old_root),
        new_root=str(destination),
        old_root_exists=old_root.is_dir(),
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
    from daecore.workspace.registry import (
        load_registry,
        workspace_entries_equivalent,
    )
    from daecore.workspace.scope import (
        workspace_at_root,
        workspace_owning_path,
        workspaces_under_root,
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
    if not destination.is_dir():
        return f'{destination} is no longer a directory'
    if workspace_at_root(registry, destination) is not None:
        return f'{destination} was registered by another operation'
    container = workspace_owning_path(registry, destination)
    if container is not None and container.workspace_id != plan.workspace_id:
        return f'{destination} became part of another workspace'
    swallowed = tuple(
        item for item in workspaces_under_root(registry, destination)
        if item.workspace_id != plan.workspace_id
    )
    if swallowed:
        return f'{destination} now contains another registered workspace'
    return None


def run_reattach(plan: ReattachPlan, *, build_corpus) -> dict:
    """Move the root and rebuild its corpus as one recoverable unit.

    ``build_corpus(workspace_id)`` rebuilds that workspace into a fresh index
    generation and publishes it through the ordinary generation authority. It
    runs after the registry moves, because the build resolves the workspace's
    files from the registered root; the journal is what makes that ordering
    safe rather than merely convenient.
    """
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope
    from daecore.workspace.config_transaction import configuration_writer_locks
    from daecore.workspace.registry import (
        Registry,
        _save_registry_unlocked,
        load_registry,
    )

    postimage_entry = _entry_from_payload(plan.entry_postimage)
    record = {
        'schema_version': SCHEMA_VERSION,
        'transaction_id': uuid.uuid4().hex,
        'phase': 'prepared',
        'workspace_id': plan.workspace_id,
        'entry_preimage': plan.entry_preimage,
        'entry_postimage': plan.entry_postimage,
        'old_root': plan.old_root,
        'new_root': plan.new_root,
    }

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        with configuration_writer_locks():
            # One reattachment at a time. The journal is a single file, so
            # starting a second one would overwrite the first's only record of
            # what it had already moved.
            if reattach_journal_path().exists():
                raise ReattachRefused(
                    'another reattachment is in progress or needs recovery; '
                    'resolve it before starting a second one'
                )
            stale = revalidate_plan(plan)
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
            _save_registry_unlocked(updated)
            record = dict(record, phase='root_moved')
            _write_record(record)

    # The corpus rebuild runs outside the configuration locks: it is long, it
    # opens the index, and holding a registry writer lock across it would block
    # every other workspace operation for its duration. The journal, not the
    # lock, is what makes the window recoverable.
    stats = build_corpus(plan.workspace_id)
    reattach_journal_path().unlink(missing_ok=True)
    return stats


def recover_reattach(*, build_corpus=None) -> ReattachRecovery:
    """Converge an interrupted reattachment to one complete state.

    ``prepared`` means the registry write had not landed: the predecessor is
    intact and the journal is dropped. ``root_moved`` means the registry
    already names the new root, so the successor is the only consistent
    outcome and the corpus rebuild is completed. Without a builder the
    condition is reported as pending rather than claimed as finished — an
    unbuilt corpus under a moved root is not a completed reattachment.
    """
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    try:
        record = _read_record()
    except (OSError, ValueError) as exc:
        return ReattachRecovery('corrupt', str(exc))
    if record is None:
        return ReattachRecovery('none')

    from daecore.workspace.config_transaction import configuration_writer_locks
    from daecore.workspace.registry import (
        load_registry,
        workspace_entries_equivalent,
    )

    def matches_image(live, image) -> bool:
        """Compare a journal image while tolerating only availability drift.

        Enabling a disabled workspace is the documented repair before corpus
        recovery. It must not make the root-move journal corrupt, while every
        identity, location, name, provenance, and creation field remains
        exact.
        """
        import dataclasses

        return workspace_entries_equivalent(
            dataclasses.replace(live, disabled=image.disabled), image,
        )

    try:
        preimage = _entry_from_payload(record['entry_preimage'])
        postimage = _entry_from_payload(record['entry_postimage'])
    except (KeyError, TypeError, ValueError) as exc:
        return ReattachRecovery('corrupt', f'journal entry is invalid: {exc}')

    phase = record.get('phase')
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        with configuration_writer_locks():
            try:
                registry = load_registry()
            except (OSError, ValueError) as exc:
                return ReattachRecovery('corrupt', f'registry unreadable: {exc}')
            live = registry.get(preimage.workspace_id)
            if live is None:
                return ReattachRecovery(
                    'corrupt',
                    'the reattached workspace is no longer registered',
                )
            at_preimage = matches_image(live, preimage)
            at_postimage = matches_image(live, postimage)
            if phase == 'prepared':
                if at_preimage:
                    reattach_journal_path().unlink(missing_ok=True)
                    return ReattachRecovery(
                        'reverted', 'the root move never landed',
                    )
                if at_postimage:
                    record = dict(record, phase='root_moved')
                    _write_record(record)
                    phase = 'root_moved'
                else:
                    return ReattachRecovery(
                        'corrupt',
                        'the registry matches neither reattachment image',
                    )
            if phase != 'root_moved':
                return ReattachRecovery(
                    'corrupt', f'unknown reattachment phase {phase!r}',
                )
            if not at_postimage:
                # Someone converged the registry back to the old root; the
                # successor cannot be completed from here.
                if at_preimage:
                    reattach_journal_path().unlink(missing_ok=True)
                    return ReattachRecovery(
                        'reverted', 'the registry was restored to the old root',
                    )
                return ReattachRecovery(
                    'corrupt', 'the registry matches neither reattachment image',
                )

    if build_corpus is None:
        return ReattachRecovery(
            'pending',
            f'{postimage.display_name} moved to {postimage.root_path}; its '
            'corpus rebuild did not complete — run `daecore refresh`',
        )
    if live.disabled:
        from daecore.workspace.scope import (
            command_argument,
            display_label,
            selector_argument,
        )

        label = display_label(live, registry)
        token = selector_argument(live, registry)
        path_token = command_argument(postimage.root_path)
        return ReattachRecovery(
            'pending',
            f'{label} moved to {postimage.root_path}, but it is disabled; run '
            f'`daecore enable {token}` and retry '
            f'`daecore absorb {path_token} --reattach {token}`',
        )
    try:
        build_corpus(postimage.workspace_id)
    except Exception as exc:  # noqa: BLE001 - journal keeps the move recoverable
        from daecore.workspace.scope import (
            command_argument,
            display_label,
            selector_argument,
        )

        label = display_label(postimage, registry)
        token = selector_argument(postimage, registry)
        path_token = command_argument(postimage.root_path)
        return ReattachRecovery(
            'pending',
            f'{label} moved to {postimage.root_path}, but its corpus rebuild '
            f'is still pending ({type(exc).__name__}: {exc}); retry '
            f'`daecore absorb {path_token} --reattach {token}`',
        )
    reattach_journal_path().unlink(missing_ok=True)
    return ReattachRecovery(
        'completed',
        f'{postimage.display_name} finished reattaching to {postimage.root_path}',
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
