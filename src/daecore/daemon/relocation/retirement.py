"""Removal of what a home move leaves behind, once its completion authorizes it.

The folder a finished move left is removed by the list of what the move carried: its content is
never compared, and anything the list does not name stays where it is. A copy an undone move set
aside is evidence, so it is removed only while it still matches its recorded digest.
"""
from __future__ import annotations

import contextlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore.daemon.relocation.copy import (
    protected_payload_sha256,
    read_relocation_record,
    record_relocation_retirement,
    relocation_record_path,
    relocation_work_home,
)
from daecore.daemon.relocation.state import relocation_paths_equal
from daecore.operation_files import collection, observation
from daecore.operation_files.results import WorkError, WorkResult
from daecore.operation_files.work_area import WorkArea
from daecore.private_files import create_private_directory
from daecore.relay_support.protocol import is_lower_hex
from daecore.relay_support.startup_files import SET_ASIDE_MARKER_NAME


def _candidate(record):
    if record['method'] == 'rename':
        return None  # A rename leaves no old folder: the folder itself moved.
    if record['phase'] == 'activated':
        return Path(record['source']), record['source_identity'], None
    retained = record['retained_target']
    if record['phase'] == 'rolled-back' and retained is not None:
        if retained['disposition'] == 'absent':
            return None
        if retained['disposition'] == 'redundant' and retained['sha256'] is not None:
            return Path(retained['path']), retained['identity'], retained['sha256']
    raise WorkError('relocation has no verified redundant copy; preserve its remaining files')


def _require_installation_owner(record: dict) -> None:
    from daecore.paths import home
    from daecore.security.key_material import home_identity

    survivor = record['source'] if record['phase'] == 'rolled-back' else record['target']
    if (record['home_id'] is not None and home_identity() != record['home_id']
            or record['home_id'] is None and not relocation_paths_equal(home(), survivor)):
        raise WorkError('the active installation does not own this relocation completion')


def _dependencies(root: Path, record: dict) -> None:
    from daecore.home_pointer import HOME_ENV_VAR, saved_variable
    from daecore.paths import home
    from daecore.workspace.registry import load_registry

    _require_installation_owner(record)
    if home().resolve() == root.resolve() or (
        (saved := saved_variable(HOME_ENV_VAR)) is not None and Path(saved).expanduser().resolve() == root.resolve()
    ):
        raise WorkError('this copy is still selected as the active home')
    _require_runtime_independence(root)
    for entry in load_registry().workspaces:
        if Path(entry.root_path).resolve().is_relative_to(root.resolve()):
            raise WorkError(f'a registered workspace still depends on this home: {entry.workspace_id}')


def _job_area(path: Path, root: Path) -> WorkArea:
    owner = WorkArea(relocation_work_home())
    for area in (owner, *owner.external_areas()):
        if path.parent == area.root:
            return area
    expected = WorkArea.for_publication(relocation_work_home(), root.parent / '.relocation-disposal')
    if path.parent == expected.root and not file_probe.path_exists(path, follow_symlinks=False):
        return expected
    raise WorkError('relocation disposal is outside its registered work area')


def _validate_retirement(record, completion):
    value = record['retirement']
    if value is None:
        return None
    candidate = _candidate(record)
    _require_retirement_binding(value, record, completion, candidate)
    _require_runtime_members(value['members'])
    if not value['released']:
        _job_area(Path(value['job']), Path(value['path']))
    return value


def _drain_job(group, value, record) -> None:
    """A detached tree never regains a dependency on its former pathname."""
    from daecore.paths import home, models_home

    # Custody remains binding after detachment, including on restart. Absence
    # in a newly selected cache cannot prove release in the recorded cache.
    _require_installation_owner(record)
    model_root = (Path(record['external_model_home']) if record['external_model_home'] is not None else
                  home() / record['model_home_relative'])
    if value['members'] and model_root.resolve() != models_home().resolve():
        raise WorkError('the recorded model cache is not active; its runtime leases remain protected')
    root = Path(value['path'])
    if group.reference != json.dumps(value, sort_keys=True):
        raise WorkError('relocation disposal belongs to another retirement')
    detached = group.payload / 'home'
    if not file_probe.path_exists(group.payload, follow_symlinks=False):
        create_private_directory(group.payload)
    with contextlib.ExitStack() as held:
        if record['phase'] == 'activated':
            # Path by path, so one file in use stops this pass with the rest still to move:
            # every pass goes on while the folder at the old place is still the one that moved.
            # Its marker leaves last, so a marker already taken means that folder is gone and
            # whatever is at the old place now belongs to someone else.
            present = file_probe.path_exists(root, follow_symlinks=False)
            if present and runtime_use.runtime_directory_identity(root) == tuple(value['identity']):
                _detach_copy(held, root, detached, value, record)
            elif present and not file_probe.path_exists(detached / SET_ASIDE_MARKER_NAME, follow_symlinks=False):
                raise WorkError('the retained home was replaced')
        else:
            if not file_probe.path_exists(detached, follow_symlinks=False):
                _detach_copy(held, root, detached, value, record)
            if runtime_use.runtime_directory_identity(detached) != tuple(value['identity']):
                raise WorkError('the detached home was replaced')
    _release_runtime_members(group, root, detached, value)
    group.release(reason='verified relocation copy has no remaining dependencies')


def release_relocation_copy(completion) -> tuple[WorkResult, ...]:
    """Consume immutable completion proof, never equality with today's live data."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    journal = completion.operation_journal_id
    record_path = relocation_record_path(journal)
    try:
        record = read_relocation_record(journal)
        candidate = _completed_candidate(record, completion)
        if candidate is None:
            return ()
        root = candidate[0]
        record, value = _retirement_value(record, completion, candidate, journal)
        if value['released']:
            return (WorkResult(root, 'absent', 'the relocation copy has already been retired'),)
        return _collect_copy(record, value, root, journal)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        return _retain_failed_retirement(record_path, exc)


def collect_relocation_artifacts(*, forget_last_move: bool = False) -> tuple[WorkResult, ...]:
    """One bounded cleanup pass over what home moves left.

    The last move's record is kept, so Doctor and status can still name its folder, unless
    ``forget_last_move`` is set, as a purge sets it.
    """
    from daecore.artifact_observation import ObservationBudget
    from daecore.daemon.maintenance.completion import (
        MAINTENANCE_RELEASE_KIND,
        collect_completed_operation_work,
    )
    from daecore.daemon.relocation.last_move import REMEMBERED, last_move_journal

    home = relocation_work_home()
    results = list(collect_completed_operation_work(home))
    area = WorkArea(home)
    budget = ObservationBudget()
    for path in budget.children(area.root):
        if not path.name.startswith('relocation-') or path.name.startswith('relocation-prune-'):
            continue
        journal = path.name.removeprefix('relocation-')
        try:
            record = read_relocation_record(journal)
            retired = record['retirement'] if record else None
            if retired and retired.get('released') is True:
                proof = area.root / f"{MAINTENANCE_RELEASE_KIND}-{retired['operation']}"
                if not file_probe.path_exists(proof, follow_symlinks=False):
                    # A location record that cannot be read raises here, so nothing is released
                    # while it is unknown which move the location comes from.
                    remembered = (not forget_last_move and record['phase'] == 'activated'
                                  and last_move_journal() == journal)
                    with area.open(path, timeout=0) as group:
                        if not remembered:
                            group.release(reason='completed relocation and copy retirement have both finished')
                        elif group.reason != REMEMBERED:
                            group.retain('retained', reason=REMEMBERED, reference=group.reference)
                    if not remembered and group.cleanup is not None:
                        results.append(group.cleanup)
        except (OSError, RuntimeError, ValueError) as exc:
            results.append(WorkResult(path, 'retained', str(exc)))
    results.extend(collection.collect(home))
    return tuple(results)


@dataclass(frozen=True)
class LeftFolder:
    """A folder a home move left that still holds Daecore's files, and what keeps it."""

    path: Path
    reason: str
    # The folder a finished move left, rather than a copy an undone move set aside.
    moved_from: bool


def left_by_moves() -> tuple[LeftFolder, ...]:
    """What home moves left on disk and not yet removed: their folders, and what a stopped removal took out."""
    from daecore.artifact_observation import ObservationBudget

    owner, budget = WorkArea(relocation_work_home()), ObservationBudget(seconds=60)
    left = []
    for path in budget.children(owner.root):
        journal = path.name.removeprefix('relocation-')
        if journal == path.name or not is_lower_hex(journal, 32):
            continue
        record = read_relocation_record(journal)
        retired = record['retirement'] if record else None
        if record is None or retired and retired.get('released') is True:
            continue
        with owner.open(path, timeout=0) as group:
            reason = group.reason
        moved_from = record['phase'] == 'activated'
        left.extend(LeftFolder(root, reason, moved_from) for root, identity, _preserved in _observation_copies(record)
                    if _copy_is_present(root, identity, budget))
        if retired and _holds_files(Path(retired['job']) / 'payload'):
            left.append(LeftFolder(Path(retired['job']), reason, moved_from))
    return tuple(left)


def _holds_files(directory: Path) -> bool:
    """Whether anything but empty folders is inside: removal makes its folders before it moves files in.

    A link counts as content and is never entered.
    """
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
                        or _holds_files(Path(entry.path))):
                    return True
    except FileNotFoundError:
        return False
    return False


def remove_for_purge() -> tuple[LeftFolder, ...]:
    """Finish removing what home moves left, and forget them, for a purge: nothing runs afterwards to do it.

    Passes repeat while they delete something, so one command finishes what the service spreads
    over several. The removal checks the live installation, so this runs before the home is
    taken apart. Returns what is still left, with what keeps it.
    """
    while any(item.entries_removed for item in collect_relocation_artifacts(forget_last_move=True)):
        pass
    return left_by_moves()


def observe_relocation_artifacts(budget):
    """Bounded recorded locations only; observation never hashes or releases data."""

    owner = WorkArea(relocation_work_home())
    roots = [('Relocation work', owner.root)]
    items = []
    for area in (owner, *observation.external_areas(owner.home, budget)):
        if area != owner:
            roots.append(('Relocation work', area.root))
        items.extend(observation.observe(area, budget))
    for path in budget.children(owner.root):
        suffix = path.name.removeprefix('relocation-')
        if len(suffix) != 32 or any(char not in '0123456789abcdef' for char in suffix):
            continue
        budget.check()
        try:
            record = read_relocation_record(
                suffix, read_metadata=lambda path, **_limits: budget.read_bytes(path, max_bytes=1024 * 1024))
            if record is None or record['retirement'] and record['retirement'].get('released') is True:
                continue
            copies = _observation_copies(record)
            if not copies:
                continue
            with owner.open(path, timeout=0) as group:
                reason = group.reason
            for root, identity, preserved in copies:
                if not _copy_is_present(root, identity, budget):
                    continue
                roots.append(('Relocation copies', root))
                items.append(_copy_observation(root, preserved, record, suffix, reason))
        except (OSError, RuntimeError, ValueError) as exc:
            budget.note(f'relocation ownership unavailable: {path} ({exc})')
    return tuple(items), tuple(roots)


def _require_retirement_binding(value, record, completion, candidate):
    fields = {'operation', 'path', 'identity', 'sha256', 'job', 'members', 'released', 'model_home_relative'}
    if (_invalid_retirement_envelope(value, fields)
            or _invalid_retirement_identity(value, record, completion, candidate)
            or _invalid_retirement_job(value, record)):
        raise WorkError('relocation retirement evidence is invalid')


def _require_runtime_members(members):
    names = set()
    for member in members:
        if (not isinstance(member, list) or len(member) != 3 or not isinstance(member[0], str)
                or Path(member[0]).name != member[0] or not member[0].startswith('daecore-')
                or member[0] in names or any(type(part) is not int or part < 0 for part in member[1:])
                or not member[2]):
            raise WorkError('relocation runtime retirement identity is invalid')
        names.add(member[0])


def _detach_copy(held, root, detached, value, record):
    from daecore.testing.crashpoints import crashpoint

    if runtime_use.runtime_directory_identity(root) != tuple(value['identity']):
        raise WorkError('the retained home was replaced')
    for name, device, inode in value['members']:
        member = root / 'runtime' / name
        if not file_probe.path_exists(member, follow_symlinks=False):
            continue  # An earlier pass already moved it out; its release pins it where it is now.
        try:
            pin = held.enter_context(runtime_use.RuntimeUsePin(member, exclusive=True))
        except OSError as exc:
            raise WorkError(f'active use or unverified process ownership keeps runtime {name}: {exc}') from exc
        if pin.identity != (device, inode):
            raise WorkError('a retained runtime was replaced')
    _dependencies(root, record)
    decaying = record['phase'] == 'activated'
    if not any(file_probe.path_exists(place / SET_ASIDE_MARKER_NAME, follow_symlinks=False)
               for place in ((root, detached) if decaying else (root,))):
        raise WorkError('the retained home is no longer inert')
    if decaying:
        from daecore.daemon.relocation.copy import read_source_backup

        if read_source_backup(root, journal_id=record['journal_id']) is None:
            raise WorkError("the old copy's marker no longer leads to its relocation record")
    else:
        from daecore.daemon.relocation.state import read_relocation_marker

        if protected_payload_sha256(root, model_home_relative=value['model_home_relative']) != value['sha256']:
            raise WorkError('the retained copy changed; preserve it for review')
        marker = read_relocation_marker(root)
        if marker is None or marker.journal_id != record['journal_id']:
            raise WorkError('the retained target belongs to another operation')
    _dependencies(root, record)
    if runtime_use.runtime_directory_identity(root) != tuple(value['identity']):
        raise WorkError('the retained home changed before detachment')
    if decaying:
        _detach_carried(root, detached, record['removable'])
    else:
        root.rename(detached)
    crashpoint('relocation-copy-detached')


def _detach_carried(root: Path, detached: Path, removable: dict) -> None:
    """Move what the move carried out of the old folder, for deletion; leave anything else in place.

    Content is never compared: a log that changed since the move is still Daecore's. A link is
    moved as the link it is and never entered. A name that is there again after its original was
    taken appeared after the move, so it stays. The marker leaves last, and only then is the
    folder itself removed; while anything else is left, the marker stays beside it.
    """
    paths, subtrees = set(removable['paths']), set(removable['subtrees'])
    parents = {'/'.join(parts[:depth]) for value in paths | subtrees
               for parts in [value.split('/')] for depth in range(1, len(parts))}

    def clear(directory: Path, prefix: str, destination: Path) -> bool:
        """Whether ``directory`` holds nothing once its carried entries are moved out."""
        with os.scandir(directory) as entries:
            children = sorted(entries, key=lambda entry: entry.name)
        empty = True
        for entry in children:
            relative, taken = prefix + entry.name, destination / entry.name
            if not prefix and entry.name == SET_ASIDE_MARKER_NAME:
                continue
            info = entry.stat(follow_symlinks=False)
            # A real directory only: a symlink or a junction is taken as the link it is.
            enterable = stat.S_ISDIR(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400
            if relative in subtrees or (relative in paths and not enterable):
                if file_probe.path_exists(taken, follow_symlinks=False):
                    empty = False
                    continue
                destination.mkdir(parents=True, exist_ok=True)
                Path(entry.path).rename(taken)
            elif enterable and (relative in paths or relative in parents):
                if clear(Path(entry.path), f'{relative}/', taken):
                    os.rmdir(entry.path)
                else:
                    empty = False
            else:
                empty = False
        return empty

    marker, taken = root / SET_ASIDE_MARKER_NAME, detached / SET_ASIDE_MARKER_NAME
    if clear(root, '', detached):
        if file_probe.path_exists(marker, follow_symlinks=False):
            detached.mkdir(parents=True, exist_ok=True)
            marker.rename(taken)
        root.rmdir()
    elif not file_probe.path_exists(marker, follow_symlinks=False):
        # Something appeared after the marker was taken: the folder stays, so it stays set aside.
        taken.rename(marker)


def _release_runtime_members(group, root, detached, value):
    from daecore.inference.model.cache import release_retired_runtime_lease
    from daecore.testing.crashpoints import crashpoint

    # The whole tree is now private disposal work. Each runtime moves out of
    # managed layout before its exact process gate and model lease are released.
    for index, (name, device, inode) in enumerate(value['members']):
        origin = root / 'runtime' / name
        attached, released = detached / 'runtime' / name, group.payload / f'runtime-{index}'
        current = released if file_probe.path_exists(released, follow_symlinks=False) else attached
        with runtime_use.RuntimeUsePin(current, exclusive=True, home=root) as pin:
            if pin.identity != (device, inode):
                raise WorkError('the detached runtime was replaced')
            if current == attached:
                attached.rename(released)
            # Internal caches also copied the old runtime's lease. Release
            # that duplicate only from this installation's current cache.
            release_retired_runtime_lease(origin, detached=released, pin=pin)
            pin.retire_gate(released)
        crashpoint('relocation-runtime-released')


def _completed_candidate(record, completion):
    if record is None:
        if completion.selected_identity_sha256 == completion.frozen_identity_sha256 and not completion.recovery_lineage:
            return None  # A proved cancellation before domain cutover.
        raise WorkError('relocation completion has no retained-copy record')
    state = record['retirement']
    if state is not None and set(state) == {'operation', 'released'}:
        if state != {'operation': completion.operation_id, 'released': True}:
            raise WorkError('empty relocation retirement belongs to another completion')
        return None
    cancelled = (record['phase'] == 'prepared' and record['target_identity'] is None
                 and completion.selected_identity_sha256 == completion.frozen_identity_sha256
                 and not completion.recovery_lineage)
    if cancelled and file_probe.path_exists(Path(record['source']) / SET_ASIDE_MARKER_NAME, follow_symlinks=False):
        raise WorkError('source cutover still needs recovery before its record can be released')
    candidate = None if cancelled else _candidate(record)
    if candidate is None:
        record_relocation_retirement(record, {'operation': completion.operation_id, 'released': True})
        return None
    return candidate


def _retirement_value(record, completion, candidate, journal):
    from daecore.daemon.runtime import relocation_runtimes

    root, identity, digest = candidate
    value = _validate_retirement(record, completion)
    if value is None:
        _dependencies(root, record)
        runtimes = relocation_runtimes(root)
        area = WorkArea.for_publication(relocation_work_home(), root.parent / '.relocation-disposal')
        value = {'operation': completion.operation_id, 'path': str(root), 'identity': identity,
                 'sha256': digest, 'job': str(area.root / f'relocation-prune-{journal}'),
                 'members': [[path.name, *runtime_use.runtime_directory_identity(path)] for path in runtimes],
                 'released': False, 'model_home_relative': record['model_home_relative']}
        record = record_relocation_retirement(record, value)
    return record, value


def _collect_copy(record, value, root, journal):
    job = Path(value['job'])
    area = _job_area(job, root)
    if not file_probe.path_exists(job, follow_symlinks=False):
        if not file_probe.path_exists(root, follow_symlinks=False):
            record_relocation_retirement(record, {**value, 'released': True})
            return (WorkResult(root, 'absent', 'the completed relocation copy is absent'),)
        context = area.allocate('relocation-prune', work_id=journal, state='resumable',
                                reason='relocation copy waits for its final dependencies',
                                reference=json.dumps(value, sort_keys=True), timeout=0)
    elif area.retention(job) == 'ready':
        result = area.collect_released(job)
        if result.status in {'removed', 'absent'}:
            record_relocation_retirement(record, {**value, 'released': True})
        return (result,)
    else:
        context = area.open(job, timeout=0)
    with context as group:
        _drain_job(group, value, record)
    result = group.cleanup or WorkResult(job, 'deferred', 'physical removal will retry')
    if result.status in {'removed', 'absent'}:
        record_relocation_retirement(record, {**value, 'released': True})
    return (result,)


def _retain_failed_retirement(record_path, exc):
    try:
        with WorkArea(relocation_work_home()).open(record_path, timeout=0) as group:
            reason = str(exc)[:2048]
            if group.reason != reason:
                group.retain('retained', reason=reason, reference=group.reference)
    except (OSError, RuntimeError, ValueError):
        pass  # The returned outcome still discloses unavailable evidence.
    return (WorkResult(record_path, 'retained', str(exc)),)


def _observation_copies(record):
    from daecore.daemon.relocation.state import relocation_staging_path
    from daecore.paths import home

    if record['method'] == 'rename':
        # The folder at either name is the home itself, never a copy to observe or remove.
        return []
    if record['phase'] == 'rolled-back':
        retained = record['retained_target']
        if retained is None or retained['path'] is None:
            return []
        copies = [(Path(retained['path']), retained['identity'], retained['disposition'] != 'redundant')]
    else:
        copies = [(Path(record['source']), record['source_identity'], False)]
        if record['phase'] in {'prepared', 'copied'} and record['target_identity'] is not None:
            target = Path(record['target'])
            copies.extend((candidate, record['target_identity'], False)
                          for candidate in (target, relocation_staging_path(target))
                          if candidate.resolve() != home().resolve())
    return copies


def _require_runtime_independence(root):
    from daecore.daemon.runtime import recorded_seed_venv
    from daecore.daemon.runtime_retirement import durable_pending_target
    from daecore.daemon.update.state import read_update_state, update_state_path
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import read_runtime_pointer

    seed = recorded_seed_venv()
    if seed is not None and Path(seed).resolve().is_relative_to(root.resolve()):
        raise WorkError('the stable launcher still depends on this home')
    references = [durable_pending_target(home())]
    for name in ('current', 'current.rollback'):
        pointer = home() / 'runtime' / name
        selected = read_runtime_pointer(pointer)
        if selected is None and file_probe.path_exists(pointer, follow_symlinks=False):
            raise WorkError(f'the active runtime selector is unreadable: {pointer}')
        references.append(selected)
    update = read_update_state(update_state_path(home()))
    if update is not None and update.source_kind == 'local':
        references.append(Path(update.source_path))
    if any(path is not None and path.resolve().is_relative_to(root.resolve()) for path in references):
        raise WorkError('runtime selection or a local update source still depends on this home')


def _invalid_retirement_envelope(value, fields):
    return (not isinstance(value, dict)
                or set(value) != fields
                or type(value['released']) is not bool)


def _invalid_retirement_identity(value, record, completion, candidate):
    return (value['operation'] != completion.operation_id
                or candidate is None
                or value['model_home_relative'] != record['model_home_relative']
                or (value['path'], value['identity'], value['sha256']) != (str(candidate[0]), candidate[1], candidate[2]))


def _invalid_retirement_job(value, record):
    return (not isinstance(value['members'], list)
                or not isinstance(value['job'], str)
                or Path(value['job']).name != f"relocation-prune-{record['journal_id']}")


def _copy_is_present(root, identity, budget):
    budget.check()
    if not file_probe.path_exists(root, follow_symlinks=False):
        return False  # Detached payload is measured through its work owner.
    info = root.lstat()
    if [info.st_dev, info.st_ino] != identity:
        budget.note(f'relocation path now has another owner: {root}')
        return False
    return True


def _copy_observation(root, preserved, record, suffix, reason):
    from daecore.artifact_observation import ArtifactObservation, ArtifactVerification

    return ArtifactObservation(
        path=str(root), owner='relocation', purpose='Retained relocation copy',
        role='preserved_data' if preserved else 'relocation_copy', identity=suffix,
        compatibility='supported', compatibility_reason='Current relocation ownership record.',
        retention_reason=reason, cleanup='protected' if preserved else 'deferred',
        blockers=(reason,), created_at=record['created_at'],
        verification=ArtifactVerification(scope='Recorded ownership; payload is rechecked only before retirement.'),
        next_action=('Review potentially unique files before explicit retirement.' if preserved else
                     'Automatic cleanup retries after recovery, process and launch dependencies end.'),
    )
