"""Check that each package imports only its own layer and the layers below it."""
from __future__ import annotations

import pytest

from tests.architecture import _import_graph

# Package -> its layers, lowest first. Each package's own module holds only its purpose sentence.
LAYERS = {
    'daecore.daemon': {
        'state': (
            'daecore.daemon._version_util',
            'daecore.daemon.drain',
            'daecore.daemon.identity',
            'daecore.daemon.pidfile',
            'daecore.daemon.ticket_auth',
            'daecore.daemon.tls',
            'daecore.daemon.relocation._backup',
            'daecore.daemon.relocation.state',
            'daecore.daemon.relocation.outcome',
            'daecore.daemon.update',
            'daecore.daemon.update.state',
            'daecore.daemon.sync_policy',
            'daecore.daemon.version_policy',
        ),
        'custody': (
            'daecore.daemon.relocation.capacity',
            'daecore.daemon.relocation.copy',
            'daecore.daemon.relocation.last_move',
            'daecore.daemon.maintenance',
            'daecore.daemon.runtime',
            'daecore.daemon.uninstall_transaction',
        ),
        'switching': (
            'daecore.daemon.candidate_checks',
            'daecore.daemon.embedding_transition',
            'daecore.daemon.release_notices',
            'daecore.daemon.runtime_change',
            'daecore.daemon.runtime_install',
            'daecore.daemon.runtime_retirement',
            'daecore.daemon.runtime_switch',
            'daecore.daemon.spawn_guard',
            'daecore.daemon.status',
            'daecore.daemon.update.ownership',
        ),
        'daemon_control': (
            'daecore.daemon.admin_request',
            'daecore.daemon.disable',
            'daecore.daemon.replacement',
            'daecore.daemon.spawning',
            'daecore.daemon.trust',
        ),
        'maintenance_client': ('daecore.daemon.maintenance_client',),
        'frozen_reads': ('daecore.daemon.frozen_read_window',),
        'maintenance': (
            'daecore.daemon.fence',
            'daecore.daemon.quiescence',
            'daecore.daemon.recovery',
            'daecore.daemon.refresh_recovery',
            'daecore.daemon.relocation.recovery',
            'daecore.daemon.relocation.retirement',
        ),
        'update_transaction': (
            'daecore.daemon.update.model_evidence',
            'daecore.daemon.update.artifacts',
            'daecore.daemon.update.completion',
            'daecore.daemon.update.convergence',
            'daecore.daemon.update.dispatch',
            'daecore.daemon.update.journal',
            'daecore.daemon.update.preimage',
            'daecore.daemon.update.progress',
            'daecore.daemon.update.proof',
            'daecore.daemon.update.protocol',
            'daecore.daemon.update.recovery',
            'daecore.daemon.update.rollback',
            'daecore.daemon.update.transaction',
            'daecore.daemon.update.worker_cleanup',
        ),
        'flows': (
            'daecore.daemon.activation', 'daecore.daemon.operation_hooks', 'daecore.daemon.automatic_recovery',
            'daecore.daemon.handover_steps', 'daecore.daemon.refresh',
            'daecore.daemon.relocation', 'daecore.daemon.relocation.coordinator',
            'daecore.daemon.relocation.mover', 'daecore.daemon.relocation.planning',
            'daecore.daemon.profile_setup',
        ),
        'retrieval_client': ('daecore.daemon.retrieval_client',),
        'services': (
            'daecore.daemon.assurance',
            'daecore.daemon.assurance_provider',
            'daecore.daemon.attachments',
            'daecore.daemon.drift_state',
            'daecore.daemon.scheduler',
        ),
    },
    'daecore.daemon_process': {
        'notes': ('daecore.daemon_process.notes',),
        'observations': (
            'daecore.daemon_process.convergence',
            'daecore.daemon_process.database_observation',
            'daecore.daemon_process.name_observation',
            'daecore.daemon_process.project_scans',
            'daecore.daemon_process.resource_observation',
        ),
        'services': ('daecore.daemon_process.services',),
        'stop': ('daecore.daemon_process.stop',),
        'watch': ('daecore.daemon_process.watch',),
        'start': ('daecore.daemon_process.start',),
        'serve': ('daecore.daemon_process.serve',),
    },
    'daecore.inference': {
        'hardware': (
            'daecore.inference._execution_state',
            'daecore.inference._memory_state',
            'daecore.inference.memory_budget',
            'daecore.inference.device_memory',
            'daecore.inference.execution',
            'daecore.inference.failures',
            'daecore.inference.hardware',
            'daecore.inference.probe',
            'daecore.inference.system',
            'daecore.inference.webgpu',
        ),
        'profile': (
            'daecore.inference.batch_geometry',
            'daecore.inference.profile',
            'daecore.inference.role_health',
            'daecore.inference.sequence_budget',
        ),
        'providers': ('daecore.inference.accelerator', 'daecore.inference.providers', 'daecore.inference.cuda_scorer',
                      'daecore.inference.vulkan_scorer'),
        'model': ('daecore.inference.model', 'daecore.inference.model_fallback'),
        'sessions': ('daecore.inference.sessions',),
        'residency': ('daecore.inference.residency',),
        'roles': ('daecore.inference.roles',),
        'flows': (
            'daecore.inference.assurance',
            'daecore.inference.assurance_provider',
            'daecore.inference.model_preparation',
            'daecore.inference.passage_geometry',
            'daecore.inference.placement',
            'daecore.inference.model_progress',
            'daecore.inference.model_status',
            'daecore.inference.speed_check',
        ),
    },
    'daecore.storage': {
        'native': ('daecore.storage.native',),
        'database': ('daecore.storage.database',),
        'index': ('daecore.storage.index',),
        'root': (
            'daecore.storage.assurance',
            'daecore.storage.assurance_provider',
            'daecore.storage.encrypted_meta_schema',
            'daecore.storage.encrypted_snapshot',
            'daecore.storage.integrity',
            'daecore.storage.janitor',
            'daecore.storage.meta_store',
        ),
    },
}


# A shared entry leaves only the loop guard between its files. List each file for stronger ordering.
ONE_LAYER_PACKAGES = frozenset({
    'daecore.daemon.assurance_provider',
    'daecore.daemon.maintenance',
    'daecore.daemon.runtime',
    'daecore.inference.model',
    'daecore.inference.profile',
    'daecore.inference.roles',
    'daecore.inference.sessions',
    'daecore.storage.database',
    'daecore.storage.index',
    'daecore.storage.janitor',
})


def _within(package: str, module: str) -> bool:
    return module == package or module.startswith(package + '.')


def _placement(package: str, module: str) -> tuple[int, str] | None:
    """Use the longest matching entry so a file can have its own layer below a listed folder."""
    holders = [(len(prefix), -rank, prefix) for rank, prefixes in enumerate(LAYERS[package].values())
               for prefix in prefixes if _within(prefix, module)]
    if not holders:
        return None
    _length, lowered, prefix = max(holders)
    return -lowered, prefix


def _rank(package: str, module: str) -> int | None:
    """The layer a module of ``package`` sits in, lowest first, or None when no layer holds it."""
    if module == package:
        return -1
    placed = _placement(package, module)
    return placed[0] if placed is not None else None


def _local_ranks(package, modules):
    for name in modules:
        if _within(package, name) and (rank := _rank(package, name)) is not None:
            yield name, rank


def _upward(package: str, edges) -> list[str]:
    """Report upward imports. The coverage check separately catches unlayered modules."""
    problems = []
    for source, source_rank in _local_ranks(package, edges):
        targets = edges[source]
        for target, target_rank in _local_ranks(package, targets):
            if target_rank > source_rank:
                kinds = ", ".join(sorted(targets[target]))
                problems.append(f'{source} imports {target} ({kinds}), above its layer')
    return sorted(problems)


def test_residency_can_only_reach_the_idle_trim_in_sessions():
    targets = _import_graph.import_graph().edges['daecore.inference.residency']
    package = 'daecore.inference.sessions'
    reached = {name: kinds for name, kinds in targets.items() if _within(package, name)}
    assert reached == {package: {'deferred'}, f'{package}.startup_trim': {'deferred'}}


@pytest.mark.parametrize('package', sorted(LAYERS))
def test_every_module_has_a_layer(package):
    modules = {module for module in _import_graph.import_graph().modules if _within(package, module)}
    assert sorted(module for module in modules if _rank(package, module) is None) == []
    listed = {prefix for prefixes in LAYERS[package].values() for prefix in prefixes}
    assert sorted(listed - modules) == [], 'a listed module no longer exists; remove it'


def _whole_packages(modules) -> set[str]:
    """The listed entries that place a module beneath them: one entry standing for several files."""
    whole = set()
    for package in LAYERS:
        for module in modules:
            placed = _placement(package, module) if _within(package, module) and module != package else None
            if placed is not None and placed[1] != module:
                whole.add(placed[1])
    return whole


def test_a_package_listed_as_one_layer_is_declared():
    assert _whole_packages(_import_graph.import_graph().modules) == ONE_LAYER_PACKAGES, (
        'an entry that places files beneath it leaves the imports between them unordered; declare the '
        'package in ONE_LAYER_PACKAGES if it is one layer, or list each of its files'
    )


def test_a_folder_listed_as_one_entry_is_found(monkeypatch):
    monkeypatch.setitem(LAYERS['daecore.daemon'], 'flows', ('daecore.daemon.example',))
    modules = {*_import_graph.import_graph().modules, 'daecore.daemon.example.copy'}

    assert _whole_packages(modules) - ONE_LAYER_PACKAGES == {'daecore.daemon.example'}


def test_a_folder_whose_files_are_each_listed_keeps_their_order(monkeypatch):
    layers = LAYERS['daecore.daemon']
    monkeypatch.setitem(layers, 'custody', (*layers['custody'], 'daecore.daemon.example.copy'))
    monkeypatch.setitem(layers, 'flows', ('daecore.daemon.example', 'daecore.daemon.example.recovery'))
    copy, recovery = 'daecore.daemon.example.copy', 'daecore.daemon.example.recovery'
    modules = {*_import_graph.import_graph().modules, copy, recovery}

    # Each file is placed by its own entry, so the folder is no one-layer package and its files stay ordered.
    assert _whole_packages(modules) - ONE_LAYER_PACKAGES == set()
    assert _upward('daecore.daemon', {copy: {recovery: frozenset({'deferred'})}}) == [
        f'{copy} imports {recovery} (deferred), above its layer',
    ]
    assert _upward('daecore.daemon', {recovery: {copy: frozenset({'module'})}}) == []
    # A file of the folder that no entry of its own lists falls to the folder's entry again.
    assert _whole_packages({*modules, 'daecore.daemon.example.state'}) - ONE_LAYER_PACKAGES == {
        'daecore.daemon.example',
    }


def test_a_folder_listed_below_one_of_its_files_leaves_that_file_in_its_own_layer(monkeypatch):
    layers = LAYERS['daecore.daemon']
    state, recovery = 'daecore.daemon.example.state', 'daecore.daemon.example.recovery'
    monkeypatch.setitem(layers, 'state', (*layers['state'], 'daecore.daemon.example', state))
    monkeypatch.setitem(layers, 'flows', (*layers['flows'], recovery))
    low, middle = 'daecore.daemon.identity', 'daecore.daemon.runtime_change'

    assert _whole_packages({*_import_graph.import_graph().modules, state, recovery}) - ONE_LAYER_PACKAGES == set()
    # The lowest layer may use the folder's lowest file, whose import runs the folder's own module first.
    assert _upward('daecore.daemon', {low: {state: frozenset({'deferred'}),
                                            'daecore.daemon.example': frozenset({'deferred'})}}) == []
    # The file listed higher keeps its own layer: nothing below it may import it, the folder's lower file included.
    assert _upward('daecore.daemon', {middle: {recovery: frozenset({'module'})},
                                      state: {recovery: frozenset({'deferred'})}}) == [
        f'{state} imports {recovery} (deferred), above its layer',
        f'{middle} imports {recovery} (module), above its layer',
    ]


@pytest.mark.parametrize('package', sorted(LAYERS))
def test_imports_point_down_the_layers(package):
    problems = _upward(package, _import_graph.import_graph().edges)
    assert problems == [], '\n'.join(problems)


@pytest.mark.parametrize(
    ('source', 'target', 'kind'),
    [
        ('daecore.daemon.identity', 'daecore.daemon.update.ownership', 'deferred'),
        ('daecore.daemon.spawning', 'daecore.daemon.automatic_recovery', 'deferred'),
        ('daecore.daemon.update.transaction', 'daecore.daemon.activation', 'deferred'),
        ('daecore.inference.hardware', 'daecore.inference.accelerator', 'module'),
        ('daecore.inference.profile.state', 'daecore.inference.model.registry', 'deferred'),
        ('daecore.inference.model.cache', 'daecore.inference.sessions.model_worker', 'deferred'),
        ('daecore.inference.sessions.startup_trim', 'daecore.inference.residency', 'deferred'),
        ('daecore.inference.roles.embedding', 'daecore.inference.model_status', 'string'),
        ('daecore.storage.native', 'daecore.storage.index.lexical', 'deferred'),
        ('daecore.storage.database.fs_probe', 'daecore.storage.index.errors', 'module'),
        ('daecore.storage.database.encrypted', 'daecore.storage.index', 'deferred'),
        ('daecore.storage.index.connections', 'daecore.storage.janitor', 'deferred'),
        ('daecore.storage.index.errors', 'daecore.storage.meta_store', 'string'),
    ],
)
def test_an_upward_import_is_found(source, target, kind):
    package = next(package for package in LAYERS if _within(package, source))
    edges = {module: dict(targets) for module, targets in _import_graph.import_graph().edges.items()}
    edges.setdefault(source, {})[target] = frozenset({kind})
    assert _upward(package, edges) == [f'{source} imports {target} ({kind}), above its layer']
