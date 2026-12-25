"""Scheduled resource evidence assembled from read-only domain observations."""
from __future__ import annotations

import os
from collections.abc import Callable, Generator, Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from daecore.artifact_observation import (
    ArtifactObservation,
    ObservationBudget,
    ObservationLimit,
)


@dataclass(frozen=True, slots=True)
class ArtifactCollection:
    observation: dict
    measurement_roots: tuple[tuple[str, Path], ...]


# Resume unfinished disk walks every 30 seconds. A time-limited artifact or
# database inventory starts fresh and gets at most three early retries.
CUT_SHORT_RETRY_SEC = 30.0
CUT_SHORT_RETRIES = 3


@dataclass
class _Progress:
    samples: Generator | None = None


def resource_observation_task(config, *, checkpoint_observer) -> Callable[[], float | None]:
    """The scheduled census, asking the scheduler to run it again soon after a time-limited result."""
    retries = 0
    progress = _Progress()

    def run() -> float | None:
        nonlocal retries
        cut_short = refresh_resources(config, checkpoint_observer=checkpoint_observer, progress=progress)
        if progress.samples is not None:
            return CUT_SHORT_RETRY_SEC
        if cut_short and retries < CUT_SHORT_RETRIES:
            retries += 1
            return CUT_SHORT_RETRY_SEC
        retries = 0
        return None

    return run


def refresh_resources(config, *, checkpoint_observer, progress: _Progress | None = None) -> bool:
    """Publish one bounded slice, retaining the iterator only in the scheduled task."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.CONTROL_PLANE, Effect.MUTATE)
    samples = progress.samples if progress is not None else None
    if samples is None:
        samples = _resource_samples(config, checkpoint_observer=checkpoint_observer)
    try:
        pending, retry_inventory = next(samples)
    except BaseException:
        if progress is not None:
            progress.samples = None
        samples.close()
        raise
    if progress is not None:
        progress.samples = samples if pending else None
    if not pending or progress is None:
        samples.close()
    return retry_inventory


def _resource_samples(config, *, checkpoint_observer):
    """Collect one inventory and keep its artifact identities with the disk traversal that measures them."""
    from _daecore_entry import managed_python_root
    from daecore.daemon.runtime import inspect_seed_launcher
    from daecore.inference.profile import probe_hardware
    from daecore.inference.system import system_details
    from daecore.paths import home, models_home

    # Collapse dot segments for containment without resolving linked entries.
    owner_home = Path(os.path.abspath(home()))
    pythons = Path(os.path.abspath(managed_python_root()))
    # Decisive roots first and environment trees last: a budget that runs out
    # then leaves only runtime files partly measured, and says so. The managed
    # Pythons live in a per-user Daecore folder outside the home.
    roots = [('Installation', owner_home), ('Models', models_home()), ('Other Daecore files', pythons.parent)]
    index = Path(os.path.abspath(config.index_path))
    seed = inspect_seed_launcher().seed_venv
    if seed is not None:
        roots.append(('Launcher', seed))
    from daecore._atomic_file import atomic_write_bytes
    from daecore.daemon_process.database_observation import database_budget, observe_databases
    from daecore.resources import (
        FILENAME,
        disk_coverage,
        encode_resources,
        measure_resource_slices,
        read_resources,
    )
    from daecore.storage.index.pointer import index_file_family

    artifact_budget = ObservationBudget()
    collection = collect_artifacts(config, owner_home, checkpoint_observer=checkpoint_observer, budget=artifact_budget)
    # Its time starts here, so a slow collection cannot spend the databases' budget.
    databases_budget = database_budget()
    artifacts = observe_databases(config, owner_home, collection.observation, budget=databases_budget)
    samples = measure_resource_slices(
        (*roots, *collection.measurement_roots, ('Runtimes', pythons), ('Runtimes', owner_home / 'runtime')),
        index_family=index_file_family(index) if not index.is_relative_to(owner_home) else None,
        artifacts=tuple(ArtifactObservation.from_dict(row) for row in artifacts['items']),
    )
    previous = read_resources(owner_home)['disk']
    hardware = list(system_details(probe_hardware()))
    retry_inventory = artifact_budget.timed_out or databases_budget.timed_out or databases_budget.read_ran_late
    with closing(samples):
        for disk, measured in samples:
            pending, _ = disk_coverage(disk)
            if disk['state'] == 'partial' and previous.get('roots') == disk['roots']:
                last = ({k: previous[k] for k in ('observed_at', 'unique_file_bytes')}
                        if previous['state'] == 'available' else previous.get('last_complete'))
                if last and last['observed_at'] <= disk['observed_at']:
                    disk['last_complete'] = last
            artifacts['items'] = [item.as_dict() for item in measured]
            encoded = encode_resources(disk=disk, hardware=hardware, artifacts=artifacts)
            if not atomic_write_bytes(owner_home / FILENAME, encoded):
                raise OSError('resource observation could not be published')
            yield pending, retry_inventory


def _other_recovery(home: Path, budget: ObservationBudget):
    for root, omitted in ((home / 'recovery', {'updates', 'checkpoints'}), (home / 'backups', set())):
        for path in budget.children(root):
            if path.name.startswith('.') or path.name in omitted:
                continue
            damaged = path.name.startswith('damaged-') and root.name == 'recovery'
            yield ArtifactObservation(
                path=str(path.absolute()), owner='recovery',
                purpose='Potentially unique damaged data' if damaged else 'Retained recovery files',
                role='damaged_data' if damaged else 'unclassified_backup', identity=str(path.absolute()),
                compatibility_reason='No current recovery contract has verified these contents.',
                retention_reason='May contain unique user data or evidence for an unresolved operation.',
                cleanup='protected', next_action='Review ownership and recovery value before any explicit retirement.',
            )


def collect_artifacts(config, home: Path, *,
                      checkpoint_observer: Callable[[Path, ObservationBudget], Iterable[ArtifactObservation]],
                      budget: ObservationBudget | None = None) -> ArtifactCollection:
    """Background metadata observation; domain readers never collect or repair."""
    from daecore.daemon.runtime import observe_runtime_artifacts
    from daecore.daemon.update.artifacts import observe_update_artifacts
    from daecore.inference.model.cache import observe_model_artifacts
    from daecore.operation_files import observation
    from daecore.operation_files.work_area import WorkArea
    from daecore.resources.artifacts import build_observation
    from daecore.storage.index.generations.artifacts import observe_generation_artifacts

    budget = budget or ObservationBudget()
    runtime_roles = {}
    measurement_roots = []

    def updates():
        census = observe_update_artifacts(home, budget)
        runtime_roles.update(census.runtime_roles)
        return census.artifacts

    def work():
        yield from observation.observe(WorkArea(home), budget)
        areas = observation.external_areas(home, budget)
        measurement_roots.extend(('Temporary work', area.root) for area in areas)
        for area in areas:
            yield from observation.observe(area, budget)

    def relocations():
        from daecore.daemon.relocation.retirement import observe_relocation_artifacts

        observations, roots = observe_relocation_artifacts(budget)
        measurement_roots.extend(roots)
        return observations

    readers = (
        ('updates', updates),
        ('runtimes', lambda: observe_runtime_artifacts(home, budget, recorded_roles=runtime_roles)),
        ('checkpoints', lambda: checkpoint_observer(home, budget)),
        ('models', lambda: observe_model_artifacts(budget)),
        ('indexes', lambda: observe_generation_artifacts(Path(config.index_path), budget)),
        ('work', work),
        ('relocation', relocations),
        ('recovery', lambda: _other_recovery(home, budget)),
    )
    def observed():
        for owner, reader in readers:
            try:
                budget.check()
                yield from reader()
            except ObservationLimit:
                budget.note(f'{owner}: observation is incomplete because its budget was exhausted.')
            except Exception as exc:  # noqa: BLE001 - independent diagnostic owners must not hide each other
                budget.note(f'{owner}: observation unavailable ({exc})')

    # Building the observation is what fills the roots.
    return ArtifactCollection(build_observation(observed(), budget=budget), tuple(measurement_roots))
