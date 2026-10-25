"""Scheduled resource evidence assembled from read-only domain observations."""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from daecore.artifact_observation import (
    MAX_ARTIFACT_OBSERVATIONS,
    ArtifactObservation,
    ObservationBudget,
    ObservationLimit,
)
from daecore.time_utils import utc_now


@dataclass(frozen=True, slots=True)
class ArtifactCollection:
    observation: dict
    measurement_roots: tuple[tuple[str, Path], ...]


def refresh_resources(config, *, checkpoint_observer) -> None:
    """Reuse the daemon scheduler, model home and hardware display owners."""
    from daecore.daemon.runtime import inspect_seed_launcher
    from daecore.inference.profile import probe_hardware
    from daecore.inference.system import system_details
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.paths import home, models_home

    require_operation_authority(Authority.CONTROL_PLANE, Effect.MUTATE)
    # Collapse dot segments for containment without resolving linked entries.
    owner_home = Path(os.path.abspath(home()))
    roots = [('Models', models_home()), ('Installation', owner_home)]
    index = Path(os.path.abspath(config.index_path))
    seed = inspect_seed_launcher().seed_venv
    if seed is not None:
        roots.append(('Launcher', seed))
    from daecore._atomic_file import atomic_write_bytes
    from daecore.resources import FILENAME, encode_resources, measure_resources
    from daecore.storage.index.pointer import index_file_family

    collection = collect_artifacts(config, owner_home, checkpoint_observer=checkpoint_observer)
    artifacts = collection.observation
    disk, measured = measure_resources(
        (*roots, *collection.measurement_roots),
        index_family=index_file_family(index) if not index.is_relative_to(owner_home) else None,
        artifacts=tuple(ArtifactObservation.from_dict(row) for row in artifacts['items']),
    )
    artifacts['items'] = [item.as_dict() for item in measured]
    hardware = system_details(probe_hardware())
    encoded = encode_resources(disk=disk, hardware=list(hardware), artifacts=artifacts)
    if not atomic_write_bytes(owner_home / FILENAME, encoded):
        raise OSError('resource observation could not be published')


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
    from daecore.daemon.update_transaction import observe_update_artifacts
    from daecore.inference.model.cache import observe_model_artifacts
    from daecore.storage.index.generations import observe_generation_artifacts
    from daecore.work import WorkArea

    budget = budget or ObservationBudget()
    items = []
    encoded_bytes = 0
    runtime_roles = {}
    measurement_roots = []

    def updates():
        census = observe_update_artifacts(home, budget)
        runtime_roles.update(census.runtime_roles)
        return census.artifacts

    def work():
        coordinator = WorkArea(home)
        yield from coordinator.observe_artifacts(budget)
        areas = coordinator.publication_areas(budget=budget)
        measurement_roots.extend(('Temporary work', area.root) for area in areas)
        for area in areas:
            yield from area.observe_artifacts(budget)

    def relocations():
        from daecore.daemon.relocation_retirement import observe_relocation_artifacts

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
    for owner, reader in readers:
        try:
            budget.check()
            for item in reader():
                if len(items) >= MAX_ARTIFACT_OBSERVATIONS:
                    budget.note('Artifact entry limit reached; additional artifacts are not listed.')
                    raise ObservationLimit('artifact entry limit reached')
                row = item.as_dict()
                encoded_bytes += len(json.dumps(row).encode('utf-8'))
                if encoded_bytes > 384 * 1024:
                    budget.note('Artifact details exceed the observation byte budget; coverage is partial.')
                    raise ObservationLimit('artifact byte budget exhausted')
                items.append(row)
        except ObservationLimit:
            budget.note(f'{owner}: observation is incomplete because its budget was exhausted.')
        except Exception as exc:  # noqa: BLE001 - independent diagnostic owners must not hide each other
            budget.note(f'{owner}: observation unavailable ({exc})')
    return ArtifactCollection(
        {'state': 'partial' if budget.issues else 'available', 'observed_at': utc_now().isoformat(),
         'items': items, 'issues': budget.issues}, tuple(measurement_roots),
    )
