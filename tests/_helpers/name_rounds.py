"""Run code reference check rounds through the store's real round entry point, and read what they published."""
from __future__ import annotations

from itertools import batched

from daecore.memory.code_references.check_record import UncheckedReason
from daecore.memory.code_references.decisions import NameObservation
from daecore.memory.code_references.listings import AliasListing
from daecore.memory.code_references.rounds import RoundProject
from daecore.memory.code_references.targets import target_key


def publish_round(store, at, present=False, *, workspaces=('workspace',), boot='boot', coverage_hash='a' * 64,
                  coverage=None, unchecked=None, files=None, witness=None, aliases=None, capture=None,
                  set_aside=frozenset(), still_valid=lambda: True, cancelled=None):
    """One round whose checks of ``workspaces`` start at ``at`` and finish a second later.

    ``present`` says whether each check found each name: a bool for every name, or a callable taking the
    target and the workspace. ``unchecked`` maps a workspace the round could not check to the reason,
    ``files`` returns the physical files a check matched for a target in a workspace, and ``witness`` the path
    that proves one; by default a written path with one file is its own witness. ``aliases`` maps a checked
    workspace to the (logical, physical) path of each file its check listed under the root ``/<workspace>``.
    Returns the round's
    ``RoundReport``.
    """
    capture = store.capture_name_targets() if capture is None else capture
    unchecked = unchecked or {}
    projects, checked = [], []
    for workspace in workspaces:
        if workspace in unchecked:
            projects.append(RoundProject(workspace, unchecked=UncheckedReason(unchecked[workspace])))
            continue
        listed = tuple(sorted((aliases or {}).get(workspace, ())))

        def pages(size, paths=listed):
            yield from batched(paths, size)

        listing = AliasListing.capture(listed, pages)
        projects.append(RoundProject(workspace, f'scan-{workspace}-{at}', boot, at, at + 1, coverage_hash,
                                     listing=listing, root=f'/{workspace}'))
        checked.append(workspace)

    def found(target, workspace):
        return present(target, workspace) if callable(present) else present

    def observed(target, workspace):
        paths = tuple(files(target, workspace)) if files is not None else ()
        hit = found(target, workspace)
        proof = (witness(target, workspace) if witness is not None else target.reference.value
                 if len(paths) == 1 and 'path' in target.reference.kinds else None)
        return NameObservation(workspace, f'scan-{workspace}-{at}', boot, at, at + 1, coverage_hash, hit,
                               witness_path=proof if hit else None, coverage=coverage,
                               file_paths=paths if hit else ())

    observations = {target: {workspace: observed(target, workspace) for workspace in checked}
                    for target in capture.targets if target_key(target) not in set_aside}
    return store.publish_name_round(capture, tuple(projects), observations.__getitem__, started_at=at, authorities={},
                                    set_aside=set_aside, still_valid=still_valid, cancelled=cancelled)


def name_view(store, *, workspaces=()):
    """A name support read of the published round, with ``workspaces`` registered and enabled."""
    from daecore.memory.code_references.support import NameSupportRead
    from daecore.workspace.registry import Registry, WorkspaceEntry

    entries = tuple(WorkspaceEntry(workspace, workspace, f'/{workspace}') for workspace in workspaces)
    return NameSupportRead(store.database, registry=Registry(workspaces=entries))


def histories(store, record_ids) -> dict:
    """Each name's rows in the published round, by (record, assertion, name key) and then by project."""
    found = store.database.name_round_rows(store.database.name_published_round(), tuple(record_ids))
    return {key: {workspace: row.history for workspace, row in rows.items()} for key, rows in found.items()}


def matched_files(store, record_id) -> list[tuple[str, ...]]:
    """The physical files the published round's checks matched, for each of the memory's rows."""
    found = store.database.name_round_rows(store.database.name_published_round(), (record_id,), files=True)
    return [row.files for rows in found.values() for row in rows.values()]


def flags(store, record_id) -> tuple[str, ...]:
    """The names gone from every project that flag the memory in the published round."""
    record = store.get(record_id)
    if record is None:
        return ()
    return tuple(name.name for name in name_view(store).missing(record))
