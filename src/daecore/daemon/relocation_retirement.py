"""Completion-authorized retirement of exact relocation copies."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore.daemon.relocation_copy import (
    protected_payload_sha256,
    read_relocation_record,
    record_relocation_retirement,
    relocation_record_path,
    relocation_work_home,
)
from daecore.daemon.relocation_state import RELOCATION_MARKER_NAME, relocation_paths_equal
from daecore.operation_files import WorkArea, WorkError, WorkResult
from daecore.private_files import create_private_directory


def _candidate(record):
    if record['phase'] == 'activated':
        return Path(record['source']), record['source_identity'], record['payload_sha256']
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
    from daecore.daemon.runtime import recorded_seed_venv
    from daecore.daemon.switching import durable_pending_target
    from daecore.daemon.update_state import read_update_state, update_state_path
    from daecore.home_activation import read_activation
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import read_runtime_pointer
    from daecore.setup.merge.types import SetupError
    from daecore.setup.relocation import host_path_dependencies
    from daecore.workspace.registry import load_registry

    _require_installation_owner(record)
    if home().resolve() == root.resolve() or (
        (active := read_activation()) is not None and Path(os.path.expandvars(active)).expanduser().resolve() == root.resolve()
    ):
        raise WorkError('this copy is still selected as the active home')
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
    for entry in load_registry().workspaces:
        if Path(entry.root_path).resolve().is_relative_to(root.resolve()):
            raise WorkError(f'a registered workspace still depends on this home: {entry.workspace_id}')
    try:
        blockers = host_path_dependencies(root)
    except SetupError as exc:
        raise WorkError(f'host dependencies could not be checked: {exc}') from exc
    if blockers:
        raise WorkError('; '.join(blockers[:3]))


def _job_area(path: Path, root: Path) -> WorkArea:
    owner = WorkArea(relocation_work_home())
    for area in (owner, *owner.publication_areas()):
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
    fields = {'operation', 'path', 'identity', 'sha256', 'job', 'members', 'released', 'model_home_relative'}
    candidate = _candidate(record)
    if (not isinstance(value, dict) or set(value) != fields or type(value['released']) is not bool
            or value['operation'] != completion.operation_id or candidate is None
            or value['model_home_relative'] != record['model_home_relative']
            or (value['path'], value['identity'], value['sha256']) != (str(candidate[0]), candidate[1], candidate[2])
            or not isinstance(value['members'], list)
            or not isinstance(value['job'], str)
            or Path(value['job']).name != f"relocation-prune-{record['journal_id']}"):
        raise WorkError('relocation retirement evidence is invalid')
    names = set()
    for member in value['members']:
        if (not isinstance(member, list) or len(member) != 3 or not isinstance(member[0], str)
                or Path(member[0]).name != member[0] or not member[0].startswith('daecore-')
                or member[0] in names or any(type(part) is not int or part < 0 for part in member[1:])
                or not member[2]):
            raise WorkError('relocation runtime retirement identity is invalid')
        names.add(member[0])
    if not value['released']:
        _job_area(Path(value['job']), Path(value['path']))
    return value


def _drain_job(group, value, record) -> None:
    """A detached tree never regains a dependency on its former pathname."""
    from daecore.inference.model.cache import release_retired_runtime_lease
    from daecore.paths import home, models_home
    from daecore.testing.crashpoints import crashpoint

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
        if not file_probe.path_exists(detached, follow_symlinks=False):
            if runtime_use.runtime_directory_identity(root) != tuple(value['identity']):
                raise WorkError('the retained home was replaced')
            for name, device, inode in value['members']:
                try:
                    pin = held.enter_context(runtime_use.RuntimeUsePin(root / 'runtime' / name, exclusive=True))
                except OSError as exc:
                    raise WorkError(f'active use or unverified process ownership keeps runtime {name}: {exc}') from exc
                if pin.identity != (device, inode):
                    raise WorkError('a retained runtime was replaced')
            _dependencies(root, record)
            if not file_probe.path_exists(root / RELOCATION_MARKER_NAME, follow_symlinks=False):
                raise WorkError('the retained home is no longer inert')
            if protected_payload_sha256(root, model_home_relative=value['model_home_relative']) != value['sha256']:
                raise WorkError('the retained copy changed; preserve it for review')
            if record['phase'] == 'activated':
                from daecore.daemon.relocation_copy import read_source_backup

                if read_source_backup(root, journal_id=record['journal_id']) is None:
                    raise WorkError('the original relocation locator is unavailable')
            else:
                from daecore.daemon.relocation_state import read_relocation_marker

                marker = read_relocation_marker(root)
                if marker is None or marker.journal_id != record['journal_id']:
                    raise WorkError('the retained target belongs to another operation')
            _dependencies(root, record)
            if runtime_use.runtime_directory_identity(root) != tuple(value['identity']):
                raise WorkError('the retained home changed before detachment')
            root.rename(detached)
            crashpoint('relocation-copy-detached')
        if runtime_use.runtime_directory_identity(detached) != tuple(value['identity']):
            raise WorkError('the detached home was replaced')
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
    group.release(reason='verified relocation copy has no remaining dependencies')


def release_relocation_copy(completion) -> tuple[WorkResult, ...]:
    """Consume immutable completion proof, never equality with today's live data."""
    from daecore.daemon.runtime import relocation_runtimes
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    journal = completion.operation_journal_id
    record_path = relocation_record_path(journal)
    try:
        record = read_relocation_record(journal)
        if record is None:
            if completion.selected_identity_sha256 == completion.frozen_identity_sha256 and not completion.recovery_lineage:
                return ()  # A proved cancellation before domain cutover.
            raise WorkError('relocation completion has no retained-copy record')
        state = record['retirement']
        if state is not None and set(state) == {'operation', 'released'}:
            if state != {'operation': completion.operation_id, 'released': True}:
                raise WorkError('empty relocation retirement belongs to another completion')
            return ()
        cancelled = (record['phase'] == 'prepared' and record['target_identity'] is None
                     and completion.selected_identity_sha256 == completion.frozen_identity_sha256
                     and not completion.recovery_lineage)
        if cancelled and file_probe.path_exists(Path(record['source']) / RELOCATION_MARKER_NAME, follow_symlinks=False):
            raise WorkError('source cutover still needs recovery before its record can be released')
        candidate = None if cancelled else _candidate(record)
        if candidate is None:
            record_relocation_retirement(record, {'operation': completion.operation_id, 'released': True})
            return ()
        root, identity, digest = candidate
        value = _validate_retirement(record, completion)
        if value is not None and value['released']:
            return (WorkResult(root, 'absent', 'the relocation copy has already been retired'),)
        if value is None:
            _dependencies(root, record)
            runtimes = relocation_runtimes(root)
            area = WorkArea.for_publication(relocation_work_home(), root.parent / '.relocation-disposal')
            value = {'operation': completion.operation_id, 'path': str(root), 'identity': identity,
                     'sha256': digest, 'job': str(area.root / f'relocation-prune-{journal}'),
                     'members': [[path.name, *runtime_use.runtime_directory_identity(path)] for path in runtimes],
                     'released': False, 'model_home_relative': record['model_home_relative']}
            record = record_relocation_retirement(record, value)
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
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        try:
            with WorkArea(relocation_work_home()).open(record_path, timeout=0) as group:
                reason = str(exc)[:2048]
                if group.reason != reason:
                    group.retain('retained', reason=reason, reference=group.reference)
        except (OSError, RuntimeError, ValueError):
            pass  # The returned outcome still discloses unavailable evidence.
        return (WorkResult(record_path, 'retained', str(exc)),)


def collect_relocation_artifacts() -> tuple[WorkResult, ...]:
    from daecore.artifact_observation import ObservationBudget
    from daecore.daemon.maintenance.completion import MAINTENANCE_RELEASE_KIND
    from daecore.daemon.recovery import collect_completed_operation_work

    home = relocation_work_home()
    results = list(collect_completed_operation_work(home))
    area = WorkArea(home)
    budget = ObservationBudget()
    for path in budget.children(area.root):
        if not path.name.startswith('relocation-') or path.name.startswith('relocation-prune-'):
            continue
        try:
            record = read_relocation_record(path.name.removeprefix('relocation-'))
            retired = record['retirement'] if record else None
            if retired and retired.get('released') is True:
                proof = area.root / f"{MAINTENANCE_RELEASE_KIND}-{retired['operation']}"
                if not file_probe.path_exists(proof, follow_symlinks=False):
                    with area.open(path, timeout=0) as group:
                        group.release(reason='completed relocation and copy retirement have both finished')
                    if group.cleanup is not None:
                        results.append(group.cleanup)
        except (OSError, RuntimeError, ValueError) as exc:
            results.append(WorkResult(path, 'retained', str(exc)))
    results.extend(area.collect())
    results.extend(area.collect_publications())
    return tuple(results)


def observe_relocation_artifacts(budget):
    """Bounded recorded locations only; observation never hashes or releases data."""
    from daecore.artifact_observation import ArtifactObservation, ArtifactVerification
    from daecore.daemon.relocation_state import relocation_staging_path
    from daecore.paths import home

    owner = WorkArea(relocation_work_home())
    roots = [('Relocation work', owner.root)]
    items = []
    for area in (owner, *owner.publication_areas(budget=budget)):
        if area != owner:
            roots.append(('Relocation work', area.root))
        items.extend(area.observe_artifacts(budget))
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
            if record['phase'] == 'rolled-back':
                retained = record['retained_target']
                if retained is None or retained['path'] is None:
                    continue
                copies = [(Path(retained['path']), retained['identity'], retained['disposition'] != 'redundant')]
            else:
                copies = [(Path(record['source']), record['source_identity'], False)]
                if record['phase'] in {'prepared', 'copied'} and record['target_identity'] is not None:
                    target = Path(record['target'])
                    copies.extend((candidate, record['target_identity'], False)
                                  for candidate in (target, relocation_staging_path(target))
                                  if candidate.resolve() != home().resolve())
            with owner.open(path, timeout=0) as group:
                reason = group.reason
            for root, identity, preserved in copies:
                budget.check()
                if not file_probe.path_exists(root, follow_symlinks=False):
                    continue  # Detached payload is measured through its work owner.
                info = root.lstat()
                if [info.st_dev, info.st_ino] != identity:
                    budget.note(f'relocation path now has another owner: {root}')
                    continue
                roots.append(('Relocation copies', root))
                items.append(ArtifactObservation(
                    path=str(root), owner='relocation', purpose='Retained relocation copy',
                    role='preserved_data' if preserved else 'relocation_copy', identity=suffix,
                    compatibility='supported', compatibility_reason='Current relocation ownership record.',
                    retention_reason=reason, cleanup='protected' if preserved else 'deferred',
                    blockers=(reason,), created_at=record['created_at'],
                    verification=ArtifactVerification(scope='Recorded ownership; payload is rechecked only before retirement.'),
                    next_action=('Review potentially unique files before explicit retirement.' if preserved else
                                 'Automatic cleanup retries after recovery, process and launch dependencies end.'),
                ))
        except (OSError, RuntimeError, ValueError) as exc:
            budget.note(f'relocation ownership unavailable: {path} ({exc})')
    return tuple(items), tuple(roots)
