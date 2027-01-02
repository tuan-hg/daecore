"""Check imports, patch targets and resolvable dynamic references against each package's published interface."""
from __future__ import annotations

import ast
import functools
import importlib.util
import re
import textwrap
from pathlib import Path

import pytest

from tests.architecture import _census

# Package -> the modules code outside it may import.
PUBLIC_MODULES = {
    'daecore.operation_files': frozenset({
        'daecore.operation_files',
        'daecore.operation_files.collection',
        'daecore.operation_files.observation',
        'daecore.operation_files.publication',
        'daecore.operation_files.results',
        'daecore.operation_files.work_area',
        'daecore.operation_files.work_group',
    }),
    'daecore.status': frozenset({'daecore.status', 'daecore.status.memory_health', 'daecore.status.process_memory',
                                 'daecore.status.problems', 'daecore.status.snapshot', 'daecore.status.sources',
                                 'daecore.status.source_review', 'daecore.status.watch'}),
    'daecore.resources': frozenset({'daecore.resources', 'daecore.resources.artifacts'}),
    'daecore.config': frozenset({'daecore.config'}),
    'daecore.daemon': frozenset({
        'daecore.daemon',
        'daecore.daemon.activation',
        'daecore.daemon.operation_hooks',
        'daecore.daemon.attachments',
        'daecore.daemon.automatic_recovery',
        'daecore.daemon.drain',
        'daecore.daemon.disable',
        'daecore.daemon.drift_state',
        'daecore.daemon.fence',
        'daecore.daemon.frozen_read_window',
        'daecore.daemon.identity',
        'daecore.daemon.maintenance',
        'daecore.daemon.maintenance.completion',
        'daecore.daemon.maintenance.decisions',
        'daecore.daemon.maintenance.events',
        'daecore.daemon.maintenance.identity',
        'daecore.daemon.maintenance.intent',
        'daecore.daemon.maintenance.manifest',
        'daecore.daemon.maintenance.pause_fields',
        'daecore.daemon.maintenance.records',
        'daecore.daemon.maintenance.status',
        'daecore.daemon.maintenance.verification',
        'daecore.daemon.maintenance_client',
        'daecore.daemon.pidfile',
        'daecore.daemon.profile_setup',
        'daecore.daemon.quiescence',
        'daecore.daemon.recovery',
        'daecore.daemon.replacement',
        'daecore.daemon.runtime_retirement',
        'daecore.daemon.runtime_switch',
        'daecore.daemon.refresh_recovery',
        'daecore.daemon.refresh',
        'daecore.daemon.relocation',
        'daecore.daemon.relocation.coordinator',
        'daecore.daemon.relocation.copy',
        'daecore.daemon.relocation.capacity',
        'daecore.daemon.relocation.last_move',
        'daecore.daemon.relocation.mover',
        'daecore.daemon.relocation.outcome',
        'daecore.daemon.relocation.planning',
        'daecore.daemon.relocation.retirement',
        'daecore.daemon.relocation.recovery',
        'daecore.daemon.relocation.state',
        'daecore.daemon.retrieval_client',
        'daecore.daemon.runtime',
        'daecore.daemon.runtime.packages',
        'daecore.daemon.runtime_change',
        'daecore.daemon.scheduler',
        'daecore.daemon.spawn_guard',
        'daecore.daemon.spawning',
        'daecore.daemon.status',
        'daecore.daemon.trust',
        'daecore.daemon.sync_policy',
        'daecore.daemon.ticket_auth',
        'daecore.daemon.tls',
        'daecore.daemon.uninstall_barrier',
        'daecore.daemon.uninstall_transaction',
        'daecore.daemon.candidate_checks',
        'daecore.daemon.embedding_transition',
        'daecore.daemon.handover_steps',
        'daecore.daemon.release_notices',
        'daecore.daemon.runtime_install',
        'daecore.daemon.update',
        'daecore.daemon.update.ownership',
        'daecore.daemon.update.artifacts',
        'daecore.daemon.update.state',
        'daecore.daemon.update.model_evidence',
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
        'daecore.daemon.version_policy',
    }),
    'daecore.daemon.runtime': frozenset({'daecore.daemon.runtime', 'daecore.daemon.runtime.packages'}),
    'daecore.daemon.relocation': frozenset({
        'daecore.daemon.relocation',
        'daecore.daemon.relocation.capacity',
        'daecore.daemon.relocation.coordinator',
        'daecore.daemon.relocation.copy',
        'daecore.daemon.relocation.last_move',
        'daecore.daemon.relocation.mover',
        'daecore.daemon.relocation.outcome',
        'daecore.daemon.relocation.planning',
        'daecore.daemon.relocation.recovery',
        'daecore.daemon.relocation.retirement',
        'daecore.daemon.relocation.state',
    }),
    'daecore.daemon_process': frozenset({
        'daecore.daemon_process',
        'daecore.daemon_process.convergence',
        'daecore.daemon_process.database_observation',
        'daecore.daemon_process.name_observation',
        'daecore.daemon_process.notes',
        'daecore.daemon_process.project_scans',
        'daecore.daemon_process.resource_observation',
        'daecore.daemon_process.serve',
        'daecore.daemon_process.services',
        'daecore.daemon_process.session_end',
        'daecore.daemon_process.start',
        'daecore.daemon_process.stop',
        'daecore.daemon_process.watch',
        'daecore.daemon_process.workspace_list',
    }),
    'daecore.inference': frozenset({
        'daecore.inference',
        'daecore.inference.accelerator',
        'daecore.inference.cuda_scorer',
        'daecore.inference.execution',
        'daecore.inference.failures',
        'daecore.inference.memory_budget',
        'daecore.inference.hardware',
        'daecore.inference.model',
        'daecore.inference.model.assets',
        'daecore.inference.model.bundle_state',
        'daecore.inference.model.cache',
        'daecore.inference.model.hub_transfer',
        'daecore.inference.model.registry',
        'daecore.inference.model.stage_lock',
        'daecore.inference.model.staging',
        'daecore.inference.model_fallback',
        'daecore.inference.model_preparation',
        'daecore.inference.model_progress',
        'daecore.inference.model_status',
        'daecore.inference.onnx_runtime',
        'daecore.inference.passage_geometry',
        'daecore.inference.profile',
        'daecore.inference.providers',
        'daecore.inference.residency',
        'daecore.inference.role_health',
        'daecore.inference.roles',
        'daecore.inference.roles.embedding',
        'daecore.inference.roles.lora_reranker',
        'daecore.inference.roles.reranker_bundle',
        'daecore.inference.roles.reranker_files',
        'daecore.inference.search_graph',
        'daecore.inference.sequence_budget',
        'daecore.inference.placement',
        'daecore.inference.probe',
        'daecore.inference.sessions',
        'daecore.inference.sessions.model_worker',
        'daecore.inference.sessions.locked_session',
        'daecore.inference.sessions.worker_process',
        'daecore.inference.speed_check',
        'daecore.inference.system',
        'daecore.inference.vulkan_scorer',
        'daecore.inference.word_table',
    }),
    'daecore.inference.profile': frozenset({'daecore.inference.profile'}),
    'daecore.memory': frozenset({
        'daecore.memory',
        'daecore.memory.action_preflight',
        'daecore.memory.canonical',
        'daecore.memory.canonical.access_lock',
        'daecore.memory.canonical.correction.reads',
        'daecore.memory.canonical.correction.transfer',
        'daecore.memory.canonical.database',
        'daecore.memory.canonical.erasure_ledger',
        'daecore.memory.canonical.connections',
        'daecore.memory.canonical.errors',
        'daecore.memory.canonical.location',
        'daecore.memory.canonical.query_projection',
        'daecore.memory.canonical.recall_returns',
        'daecore.memory.canonical.record_holds',
        'daecore.memory.canonical.reference_index',
        'daecore.memory.canonical.reference_cleanup',
        'daecore.memory.canonical.retry_outcomes',
        'daecore.memory.canonical.store_schema',
        'daecore.memory.annotation_writes',
        'daecore.memory.citation_choices',
        'daecore.memory.citation_lookup',
        'daecore.memory.citation_resolution',
        'daecore.memory.citation_updates',
        'daecore.memory.citation_upkeep',
        'daecore.memory.code_references',
        'daecore.memory.code_references.check_record',
        'daecore.memory.code_references.results',
        'daecore.memory.code_references.rows',
        'daecore.memory.code_references.files',
        'daecore.memory.code_references.limits',
        'daecore.memory.code_references.listings',
        'daecore.memory.code_references.published_round',
        'daecore.memory.code_references.rounds',
        'daecore.memory.code_references.support',
        'daecore.memory.code_references.targets',
        'daecore.memory.consent',
        'daecore.memory.correction',
        'daecore.memory.correction_state',
        'daecore.memory.publication',
        'daecore.memory.read_facts',
        'daecore.memory.records.correction_history.erasure',
        'daecore.memory.records.correction_history.contracts',
        'daecore.memory.records.correction_history.undone_effects',
        'daecore.memory.erasure_selection',
        'daecore.memory.evidence_inspection',
        'daecore.memory.exclusion_recovery',
        'daecore.memory.filter_request',
        'daecore.memory.filter_sql',
        'daecore.memory.filtering',
        'daecore.memory.review_queues',
        'daecore.memory.forget',
        'daecore.memory.index_projection',
        'daecore.memory.mirrored_documents',
        'daecore.memory.native_folders',
        'daecore.memory.native_import',
        'daecore.memory.native_providers',
        'daecore.memory.policy',
        'daecore.memory.projection_convergence',
        'daecore.memory.projection_outbox',
        'daecore.memory.projection_readback',
        'daecore.memory.records',
        'daecore.memory.records.annotations',
        'daecore.memory.records.authoring',
        'daecore.memory.records.authorship',
        'daecore.memory.records.citation_changes',
        'daecore.memory.records.citation_history',
        'daecore.memory.records.citation_inputs',
        'daecore.memory.records.citations',
        'daecore.memory.records.cancellation',
        'daecore.memory.records.contracts',
        'daecore.memory.records.continuity_provenance',
        'daecore.memory.records.coordinates',
        'daecore.memory.records.exclusion_identity',
        'daecore.memory.records.exclusions',
        'daecore.memory.records.metadata',
        'daecore.memory.records.origin_rights',
        'daecore.memory.records.remember',
        'daecore.memory.records.revisions',
        'daecore.memory.records.schema',
        'daecore.memory.records.succession',
        'daecore.memory.records.validation',
        'daecore.memory.reference',
        'daecore.memory.search',
        'daecore.memory.store',
        'daecore.memory.writes',
        'daecore.memory.support',
    'daecore.memory.support_reads',
    }),
    'daecore.memory.canonical.erasure_ledger': frozenset({'daecore.memory.canonical.erasure_ledger'}),
    'daecore.memory.native_import': frozenset({'daecore.memory.native_import'}),
    'daecore.retrieval': frozenset({
        'daecore.retrieval',
        'daecore.retrieval.build.candidate_seal',
        'daecore.retrieval.build.candidate_start',
        'daecore.retrieval.build.global_build',
        'daecore.retrieval.build.identity',
        'daecore.retrieval.build.ledger_candidate',
        'daecore.retrieval.build.ledger_publication',
        'daecore.retrieval.build.live_add',
        'daecore.retrieval.build.loss_checks',
        'daecore.retrieval.build.precommit',
        'daecore.retrieval.build.results',
        'daecore.retrieval.build.settling',
        'daecore.retrieval.build.source',
        'daecore.retrieval.build.source_selection',
        'daecore.retrieval.build.state',
        'daecore.retrieval.build.vectors',
        'daecore.retrieval.build.workspace_progress',
        'daecore.retrieval.build.workspaces',
        'daecore.retrieval.allowed_passages',
        'daecore.retrieval.applied_rules',
        'daecore.retrieval.candidate_cache',
        'daecore.retrieval.capacity',
        'daecore.retrieval.channel_fusion',
        'daecore.retrieval.context_composer',
        'daecore.retrieval.contracts',
        'daecore.retrieval.corpus_date',
        'daecore.retrieval.damaged_index',
        'daecore.retrieval.dense',
        'daecore.retrieval.disk_order',
        'daecore.retrieval.due_files',
        'daecore.retrieval.embedders',
        'daecore.retrieval.evidence',
        'daecore.retrieval.file_ingest',
        'daecore.retrieval.file_owners',
        'daecore.retrieval.file_turns',
        'daecore.retrieval.freshness',
        'daecore.retrieval.index_vectors',
        'daecore.retrieval.name_scan',
        'daecore.retrieval.name_history',
        'daecore.retrieval.name_moves',
        'daecore.retrieval.lexical',
        'daecore.retrieval.ledger_comparison',
        'daecore.retrieval.observed_edits',
        'daecore.retrieval.prefix_selection',
        'daecore.retrieval.presentation',
        'daecore.retrieval.query_cache',
        'daecore.retrieval.rebuild',
        'daecore.retrieval.rebuild_preflight',
        'daecore.retrieval.reranking',
        'daecore.retrieval.resource_posture',
        'daecore.retrieval.search_cache',
        'daecore.retrieval.search_preload',
        'daecore.retrieval.searcher',
        'daecore.retrieval.selection',
        'daecore.retrieval.sweep',
        'daecore.retrieval.workspace_resolution',
        'daecore.retrieval.workspace_rules',
        'daecore.retrieval.workspace_withdrawal',
    }),
    'daecore.retrieval.file_turns': frozenset({'daecore.retrieval.file_turns'}),
    'daecore.storage': frozenset({
        'daecore.storage',
        'daecore.storage.database',
        'daecore.storage.encrypted_meta_schema',
        'daecore.storage.encrypted_snapshot',
        'daecore.storage.index',
        'daecore.storage.index.chunk_projection',
        'daecore.storage.index.citation_reading',
        'daecore.storage.index.connections',
        'daecore.storage.index.diagnostics',
        'daecore.storage.index.document_reads',
        'daecore.storage.index.document_schema',
        'daecore.storage.index.document_writers',
        'daecore.storage.index.coverage_checks',
        'daecore.storage.index.errors',
        'daecore.storage.index.exact_copy',
        'daecore.storage.index.file_ledger',
        'daecore.storage.index.generations',
        'daecore.storage.index.generations.artifacts',
        'daecore.storage.index.generations.build_priority',
        'daecore.storage.index.generations.candidates',
        'daecore.storage.index.generations.lease',
        'daecore.storage.index.generations.publication',
        'daecore.storage.index.generations.retention',
        'daecore.storage.index.hygiene_review',
        'daecore.storage.index.index_copy',
        'daecore.storage.index.key',
        'daecore.storage.index.held_workspaces',
        'daecore.storage.index.lexical',
        'daecore.storage.index.link_revisions',
        'daecore.storage.index.link_view',
        'daecore.storage.index.memory_links',
        'daecore.storage.index.metadata',
        'daecore.storage.index.model_policy',
        'daecore.storage.index.name_inventory',
        'daecore.storage.index.payloads',
        'daecore.storage.index.pointer',
        'daecore.storage.index.profiles',
        'daecore.storage.index.schema',
        'daecore.storage.index.search_atoms',
        'daecore.storage.index.shared_cleanup',
        'daecore.storage.index.shared_generations',
        'daecore.storage.index.snapshots',
        'daecore.storage.index.text_match',
        'daecore.storage.index.vector_encoding',
        'daecore.storage.integrity',
        'daecore.storage.janitor',
        'daecore.storage.meta_store',
        'daecore.storage.native',
    }),
    'daecore.storage.database': frozenset({'daecore.storage.database'}),
    'daecore.server.reads.exact': frozenset({'daecore.server.reads.exact'}),
    'daecore.memory.correction': frozenset({'daecore.memory.correction'}),
    'daecore.server.tool_calls': frozenset({'daecore.server.tool_calls'}),
}
# Package -> the internals its tests and the eval harness may also reach.
TEST_INTERNALS = {
    'daecore.memory': frozenset({
        'daecore.memory.canonical.correction.erasure',
        'daecore.memory.canonical.correction.references',
        'daecore.memory.canonical.correction.row_data',
        'daecore.memory.canonical.correction.rows',
        'daecore.memory.canonical.correction.schema',
        'daecore.memory.correction.dependencies',
        'daecore.memory.correction.transaction',
        'daecore.memory.correction.undo',
        'daecore.memory.records.correction_history.derivation',
        'daecore.memory.records.correction_history.operations',
        'daecore.memory.records.correction_history.recording',
        'daecore.memory.records.correction_history.snapshots',
    }),
    'daecore.retrieval': frozenset({
        'daecore.retrieval.assurance_provider',
        'daecore.retrieval.assurance_provider.full_inspection',
        'daecore.retrieval.assurance_provider.inspection',
        'daecore.retrieval.assurance_provider.workspace_checks',
        'daecore.retrieval.build',
        'daecore.retrieval.build.cancellation',
        'daecore.retrieval.build.candidate',
        'daecore.retrieval.build.capture',
        'daecore.retrieval.build.contract',
        'daecore.retrieval.build.memory',
        'daecore.retrieval.build.metrics',
        'daecore.retrieval.build.pipeline',
        'daecore.retrieval.build.residency',
        'daecore.retrieval.ingest_governor',
        'daecore.retrieval.resource_budget',
        'daecore.retrieval.watch_specs',
    }),
    'daecore.memory.correction': frozenset({
        'daecore.memory.correction.dependencies',
        'daecore.memory.correction.transaction',
        'daecore.memory.correction.undo',
    }),
    'daecore.server.tool_calls': frozenset({
        'daecore.server.tool_calls.arguments',
        'daecore.server.tool_calls.audit',
        'daecore.server.tool_calls.content_access',
        'daecore.server.tool_calls.runtime',
        'daecore.server.tool_calls.slots',
        'daecore.server.tool_calls.worker',
    }),
}
TEST_IMPORTERS = ('tests/', 'eval/')
# Internal module -> the implementation tests that may reach it, each with the hardware or failure it fakes.
# Nothing else reaches these modules, and a test that no longer does leaves the list.
FAULT_TEST_INTERNALS = {
    'daecore.server.reads.exact._statistics': {
        'tests/server/test_browse_tools.py': 'a count that runs out of time, and how often totals are counted',
    },
    'daecore.server.reads.exact._population': {
        'tests/server/test_stored_fact_reads.py': 'a smaller date sample, so a small index is read both ways',
    },
    'daecore.assurance.ledger._chain': {
        'tests/backup/checkpoint/test_recovery_coverage.py':
            'batch valid retired events without per-event fsync to measure current-proof lookup cost',
    },
    'daecore.storage.janitor._artifacts': {
        'tests/storage/test_janitor.py': 'bound artifact inspection and exercise protected-path policy',
        'tests/storage/test_index_diagnostics.py': 'restrict maintenance pages to prove family completeness and progress',
    },
    'daecore.storage.janitor._audit': {
        'tests/storage/test_janitor.py': 'exhaust the audit scan budget to prove durable paged replay',
    },
    'daecore.status.inventory': {
        'tests/status/test_inventory.py': 'Advance refresh time and damage local authorities to prove dated cache recovery.',
    },
    'daecore.inference.assurance_provider': {
        'tests/inference/test_placement_policy.py':
            'model inventory and accelerated proof assembly with unavailable hardware',
    },
    'daecore.daemon.maintenance.adjudication': {
        'tests/daemon/test_maintenance_manifest.py':
            "a dead coordinator's barrier, with the installation identity recovery captures faked",
        'tests/daemon/_recovery_support.py':
            'installation identities and operation-recovery evidence that disagree with the crashed fence',
    },
    'daecore.inference.batch_geometry': {
        'tests/inference/test_batch_geometry.py':
            'changing VRAM and process budgets, stale readings, refused allocations and paging',
        'tests/inference/test_embedding_batches.py':
            'ceiling regrowth and failed regrowth through the embedding loop, with its waits shortened',
        'tests/inference/test_reranker_batches.py':
            'refused allocations, session replacement and ceiling regrowth while unpublished pairs remain queued',
        'tests/inference/test_worker_recovery.py':
            'one-row refusals whose admission readings must stay fresh across attempts',
    },
    'daecore.inference.sessions._recovery': {
        'tests/inference/test_worker_recovery.py':
            'refusals carrying real admission readings, observed without a worker process',
        'tests/server/test_health_tool.py':
            'worker and model faults the recovery owner records without a worker process',
    },
    'daecore.inference.device_memory': {
        'tests/inference/test_native_failures.py':
            'opaque allocator status and fatal memory observation after a different native failure',
        'tests/inference/test_worker_session.py':
            'worker budgets changing after readiness, and stale memory replies',
        'tests/inference/test_worker_process.py':
            'exhausted or unknown capacity at a worker that already holds a session',
        'tests/inference/test_batch_geometry.py':
            'missing native libraries, partial or ambiguous adapter evidence, and changing readings',
        'tests/inference/test_vulkan.py':
            'synthetic native adapters, ambiguous enumeration, enumeration failure and handle release',
    },
    'daecore.inference._execution_state': {
        'tests/inference/test_execution_state.py':
            'an abandoned queue state whose handles only garbage collection can release',
    },
    'daecore.inference.model._file_identity': {
        'tests/inference/test_model_cache_integrity.py': 'a file whose identity changes between verification and adoption',
    },
    'daecore.inference.model._locking': {
        'tests/inference/test_model_cache_ownership.py':
            'process-lock contention after part of the timeout went to the thread lock',
    },
    'daecore.inference.model.blob_store': {
        'tests/inference/test_model_cache_integrity.py':
            'a failed receipt refresh and a source file changing during publication',
        'tests/inference/test_model_cache_ownership.py':
            'a stripe acquisition that refuses an already-held global cache guard',
    },
    'daecore.inference.webgpu': {
        'tests/inference/test_placement_policy.py':
            'plugin devices and sessions that claim an accelerated provider but run material work on CPU',
        'tests/inference/test_vulkan.py':
            'mismatched runtime and plugin versions, a missing system loader, registration retries and changed devices',
        'tests/server/test_execution_profile_boot.py': 'a registered Vulkan plugin device on a host without one',
    },
    'daecore.storage.database.fs_safety': {
        'tests/storage/test_fs_safety.py':
            'drive types, reparse points, mount evidence and the cache clock a test machine cannot produce',
    },
    'daecore.storage.index.shared_collection': {
        'tests/storage/test_shared_objects.py':
            'one release step of a retired root, with a failure after its commit',
        'tests/storage/test_shared_generations.py':
            'the release queue started at a chosen payload, and a payload over the size limit',
    },
    'daecore.storage.index.shared_layout': {
        'tests/storage/test_shared_generations.py': 'the file names a catalog stores for its roots',
    },
    'daecore.storage.index.shared_objects': {
        'tests/storage/test_shared_objects.py':
            'damaged catalog rows and allocations before any descriptor exists',
        'tests/storage/test_shared_generations.py':
            'catalog handles held while descriptors are damaged or gone',
        'tests/storage/test_index_copy.py': 'which payloads are left after a copy is deleted',
    },
    'daecore.storage.index.shared_root': {
        'tests/storage/test_shared_objects.py': 'the turns and pauses while one root takes over the entries of another',
        'tests/storage/test_index_copy.py': 'a copy that stops before the new index names its own protection',
    },
}
PLUGIN_MODULES = frozenset({'assurance', 'assurance_provider'})
PLUGIN_IMPORTERS = ('src/daecore/assurance_runtime/', 'tests/assurance/')
# Files whose string literals are data, not code: their imports still count.
DATA_STRING_FILES = frozenset({
    # Rename-map fixtures: module paths as input for the baseline writer.
    'tests/architecture/test_baseline_renames.py',
    # The layer tables of daemon, storage and inference, and their upward-import examples.
    'tests/architecture/test_package_layers.py',
    # This guard's own refusal examples.
    'tests/architecture/test_public_modules.py',
})
_STRING_TARGET = re.compile(r'daecore(?:\.\w+)+(?::\w+)?')


def _packages_of(module: str) -> list[str]:
    """Every listed package that holds ``module``, the outermost first."""
    return sorted(
        (package for package in PUBLIC_MODULES if module == package or module.startswith(package + '.')),
        key=len,
    )


def _refusal(rel: str, module: str) -> str | None:
    """Why ``rel`` may not import ``module``, or None when every listed package holding it allows it."""
    for package in _packages_of(module):
        if module in PUBLIC_MODULES[package] or rel.startswith('src/' + package.replace('.', '/') + '/'):
            continue
        submodule = module[len(package) + 1:].split('.')[0]
        if submodule in PLUGIN_MODULES and rel.startswith(PLUGIN_IMPORTERS):
            continue
        if rel.startswith(TEST_IMPORTERS) and module in TEST_INTERNALS.get(package, frozenset()):
            continue
        if rel in FAULT_TEST_INTERNALS.get(module, {}):
            continue
        return f'{rel}: {module} is private to {package}; import a module it publishes'
    return None


def _literal(node: ast.AST | None) -> str | None:
    """A string the source fixes: a literal, an f-string without fields, or a sum of those."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        parts = [_literal(value) for value in node.values]
        return None if None in parts else ''.join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _literal(node.left), _literal(node.right)
        return None if left is None or right is None else left + right
    return None


_SIGNATURES = {
    'getattr': ('object', 'name', 'default'),
    'import_module': ('name', 'package'),
    '__import__': ('name', 'globals', 'locals', 'fromlist', 'level'),
}


def _positional(nodes: list[ast.AST]) -> tuple[list[ast.AST], bool]:
    """Positional arguments with literal ``*`` sequences expanded, nested ones included, and
    whether every position is known (none is past an unknown ``*``)."""
    out: list[ast.AST] = []
    for node in nodes:
        if not isinstance(node, ast.Starred):
            out.append(node)
            continue
        if not isinstance(node.value, ast.List | ast.Tuple):
            return out, False
        inner, known = _positional(node.value.elts)
        out.extend(inner)
        if not known:
            return out, False
    return out, True


def _mapping(node: ast.Dict) -> tuple[dict[str, ast.AST], bool]:
    """A literal mapping's entries as Python builds them, and whether an unknown entry may have
    overridden keys set before the mapping: later keys win, literal ``**`` expands in place, and an
    unknown ``**`` or key, nested ones included, may override every key before it."""
    out: dict[str, ast.AST] = {}
    unknown = False
    for key, value in zip(node.keys, node.values, strict=True):
        if key is None and isinstance(value, ast.Dict):
            inner, inner_unknown = _mapping(value)
            if inner_unknown:
                out.clear()
                unknown = True
            out.update(inner)
        elif key is None or _literal(key) is None:
            out.clear()
            unknown = True
        else:
            out[_literal(key)] = value
    return out, unknown


def _bound(call: ast.Call, parameters: tuple[str, ...]) -> dict[str, ast.AST]:
    """A call's arguments by parameter, as far as the source fixes them."""
    positional, _ = _positional(call.args)
    bound = dict(zip(parameters, positional, strict=False))
    for item in call.keywords:
        if item.arg is not None:
            bound[item.arg] = item.value
        elif isinstance(item.value, ast.Dict):
            # An unknown entry cannot rebind a parameter already given: Python refuses duplicates.
            bound.update(_mapping(item.value)[0])
    return bound


def _meaning(value: ast.AST, callables: dict[str, str]) -> str | None:
    """The import function an expression denotes: an attribute such as ``importlib.import_module``,
    a name that means one in this file, ``getattr(importlib, 'import_module')``, or an assignment
    expression of one of those."""
    if isinstance(value, ast.NamedExpr):
        return _meaning(value.value, callables)
    if isinstance(value, ast.Attribute):
        return value.attr if value.attr in _SIGNATURES else None
    if isinstance(value, ast.Name):
        return callables.get(value.id)
    if isinstance(value, ast.Call) and _meaning(value.func, callables) == 'getattr':
        fetched = _literal(_bound(value, _SIGNATURES['getattr']).get('name'))
        return fetched if fetched in _SIGNATURES else None
    return None


def _unpacked(target: ast.AST, value: ast.AST):
    """``(name, value)`` for each name a target takes from a literal value, unpacking nested and
    starred targets as Python does; a starred name takes a list, never a function."""
    if isinstance(target, ast.Name):
        yield target.id, value
        return
    if not isinstance(target, ast.Tuple | ast.List) or not isinstance(value, ast.Tuple | ast.List):
        return
    values, known = _positional(value.elts)
    stars = [index for index, item in enumerate(target.elts) if isinstance(item, ast.Starred)]
    if not known or len(stars) > 1:
        return
    if not stars:
        if len(values) != len(target.elts):
            return
        pairs = list(zip(target.elts, values, strict=True))
    else:
        star, after = stars[0], len(target.elts) - stars[0] - 1
        if len(values) < len(target.elts) - 1:
            return
        pairs = [*zip(target.elts[:star], values[:star], strict=True),
                 *zip(target.elts[star + 1:], values[len(values) - after:], strict=True)]
        captured = target.elts[star].value
        if not isinstance(captured, ast.Name):
            # The star captures a list, which a nested pattern then unpacks.
            pairs.append((captured, ast.List(elts=values[star:len(values) - after], ctx=ast.Load())))
    for item, inner in pairs:
        yield from _unpacked(item, inner)


def _assignments(node: ast.AST):
    """``(name, value)`` for each name a statement or expression assigns from a known expression."""
    if isinstance(node, ast.Assign):
        for target in node.targets:
            yield from _unpacked(target, node.value)
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
        yield node.target.id, node.value
    elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
        yield node.target.id, node.value


def _integer(node: ast.AST | None) -> int | None:
    """An integer the source fixes, a signed one included."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        value = _integer(node.operand)
        return None if value is None else (value if isinstance(node.op, ast.UAdd) else -value)
    return None


def _binding_counts(tree: ast.AST) -> dict[str, int]:
    """How many places in the file bind each name."""
    counts: dict[str, int] = {}

    def bind(name: str) -> None:
        counts[name] = counts.get(name, 0) + 1

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            bind(node.id)
        elif isinstance(node, ast.arg):
            bind(node.arg)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bind(node.name)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            for alias in node.names:
                bind(alias.asname or alias.name.split('.')[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bind(node.name)
        elif isinstance(node, ast.MatchAs | ast.MatchStar) and node.name:
            bind(node.name)
    return counts


def _import_callables(tree: ast.AST) -> dict[str, str]:
    """Names that mean ``getattr``, ``import_module`` or ``__import__`` here.

    A builtin counts while the file never rebinds it. Another name counts when the file binds it
    exactly once, by importing the function or assigning it, chains of such names included.
    """
    counts = _binding_counts(tree)
    callables = {name: name for name in ('getattr', '__import__') if name not in counts}
    sources: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ('importlib', 'builtins'):
            for alias in node.names:
                if alias.name == '*':
                    # A star import binds the module's functions under their own names.
                    star = ('import_module',) if node.module == 'importlib' else ('getattr', '__import__')
                    callables.update({name: name for name in star if name not in counts})
                elif alias.name in _SIGNATURES and counts.get(alias.asname or alias.name) == 1:
                    callables[alias.asname or alias.name] = alias.name
        for name, value in _assignments(node):
            if counts.get(name) == 1:
                sources[name] = value
    changed = True
    while changed:
        changed = False
        for name, value in sources.items():
            meaning = None if name in callables else _meaning(value, callables)
            if meaning is not None:
                callables[name] = meaning
                changed = True
    return callables


def _module_name(rel: str) -> str:
    parts = Path(rel).with_suffix('').parts
    parts = parts[1:] if parts[0] == 'src' else parts
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


def _package_name(rel: str) -> str:
    module = _module_name(rel)
    return module if rel.endswith('__init__.py') else module.rpartition('.')[0]


def _anchor(rel: str, node: ast.AST | None) -> str | None:
    """The package a relative name resolves against: a literal, or the file's own ``__package__``,
    ``__spec__.parent`` or ``__name__``."""
    if isinstance(node, ast.Name) and node.id == '__package__':
        return _package_name(rel)
    if isinstance(node, ast.Attribute) and node.attr == 'parent' and isinstance(node.value, ast.Name) \
            and node.value.id == '__spec__':
        return _package_name(rel)
    if isinstance(node, ast.Name) and node.id == '__name__':
        return _module_name(rel)
    return _literal(node)


def _is_none(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _import_anchor(rel: str, node: ast.AST | None) -> str | None:
    """The package ``__import__`` resolves a relative name against, from its globals argument.

    A literal mapping gives it as importlib computes it: ``__package__`` unless None, else
    ``__name__``, whole when the mapping sets ``__path__`` and without its last part otherwise; an
    unknown entry or ``__spec__`` leaves it unknown. No globals means Python refuses the relative
    import. Any other expression is taken as the file's own globals.
    """
    if node is None or _is_none(node):
        return None
    if not isinstance(node, ast.Dict):
        return _package_name(rel)
    entries, unknown = _mapping(node)
    package = entries.get('__package__')
    if package is not None and not _is_none(package):
        return _literal(package)
    spec = entries.get('__spec__')
    if unknown or (spec is not None and not _is_none(spec)):
        return None
    name = _literal(entries.get('__name__'))
    if name is None:
        return None
    return name if '__path__' in entries else name.rpartition('.')[0]


def _resolved(name: str, package: str | None) -> str | None:
    try:
        return importlib.util.resolve_name(name, package)
    except (ImportError, ValueError):
        return None


def _dotted(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """``alias.a.b`` as a module path, when the chain starts at a bound package."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name) and node.id in aliases:
        return '.'.join([aliases[node.id], *reversed(parts)])
    return None


def _reached_modules(rel: str, tree: ast.AST) -> list[str]:
    path = _census.REPO / rel
    modules: list[str] = []
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets = _census.resolve_import_target(path, node) if rel.startswith('src/') else []
            for alias in node.names:
                modules.append(alias.name)
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    aliases[alias.name.split('.')[0]] = alias.name.split('.')[0]
            modules.extend(targets)
        elif isinstance(node, ast.ImportFrom):
            if rel.startswith('src/'):
                bases = _census.resolve_import_target(path, node)
                base = _census.absolute_from_module(path, node) if node.level else node.module
            else:
                bases, base = [node.module or ''], node.module
            modules.extend(bases)
            for alias in node.names:
                # `from package import submodule` reaches the submodule, and binds it.
                if base:
                    modules.append(f'{base}.{alias.name}')
                    aliases[alias.asname or alias.name] = f'{base}.{alias.name}'
    callables = _import_callables(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            dotted = _dotted(node, aliases)
            if dotted:
                modules.append(dotted)
            continue
        if not isinstance(node, ast.Call):
            continue
        name = _meaning(node.func, callables)
        if name not in _SIGNATURES:
            continue
        bound = _bound(node, _SIGNATURES[name])
        target = _literal(bound.get('name'))
        if target is None:
            continue
        if name == 'getattr':
            owner_node = bound.get('object')
            owner = _dotted(owner_node, aliases) or (
                aliases.get(owner_node.id) if isinstance(owner_node, ast.Name) else None
            )
            if owner and target:
                modules.append(f'{owner}.{target}')
        elif name == 'import_module':
            target = _resolved(target, _anchor(rel, bound.get('package')))
            if target:
                modules.append(target)
        else:
            level = _integer(bound.get('level'))
            if level is not None and level < 0:
                continue
            if level:
                # A positive level is relative to the globals' package, and the name may be empty. Python
                # refuses a level that climbs past the top-level package, so such a call reaches nothing.
                anchor = _import_anchor(rel, bound.get('globals'))
                if not anchor or level > anchor.count('.') + 1:
                    continue
                target = _resolved('.' * level + target, anchor)
            if not target:
                continue
            modules.append(target)
            fromlist = bound.get('fromlist')
            if isinstance(fromlist, ast.List | ast.Tuple | ast.Set):
                items, _ = _positional(fromlist.elts)
                modules.extend(f'{target}.{item}' for item in map(_literal, items) if item)
    return modules


def _replaced_values(tree: ast.AST) -> set[int]:
    """Every node inside a literal mapping's value that a later literal key replaces, across nested
    ``**`` mappings: Python discards that value, so its strings name nothing. An unknown entry may or
    may not replace a key, so the values before it stay."""
    replaced: set[int] = set()

    def merge(mapping: ast.Dict, live: dict[str, ast.AST]) -> None:
        for key, value in zip(mapping.keys, mapping.values, strict=True):
            if key is None and isinstance(value, ast.Dict):
                merge(value, live)
            elif key is not None and _literal(key) is not None:
                earlier = live.get(_literal(key))
                if earlier is not None:
                    replaced.update(id(node) for node in ast.walk(earlier))
                live[_literal(key)] = value

    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            merge(node, {})
    return replaced


def _string_reaches(rel: str, tree: ast.AST) -> list[str]:
    modules: list[str] = []
    replaced = _replaced_values(tree)
    for node in ast.walk(tree):
        value = None if id(node) in replaced else _literal(node)
        if value is None:
            continue
        if 'import' in value:
            # A code string runs with the file's globals, and one inside it is read in turn.
            try:
                code = ast.parse(textwrap.dedent(value))
            except (SyntaxError, ValueError):
                code = None
            if code is not None:
                modules.extend(_reached_modules(rel, code))
                modules.extend(_string_reaches(rel, code))
        for match in _STRING_TARGET.finditer(value):
            parts = match.group(0).replace(':', '.').split('.')
            modules.extend('.'.join(parts[:depth]) for depth in range(2, len(parts) + 1))
    return modules


def _modules_in_source(rel: str, text: str) -> list[str]:
    """Every module one file's source reaches, in the order the scan finds them."""
    tree = ast.parse(text)
    modules = _reached_modules(rel, tree)
    if rel not in DATA_STRING_FILES:
        modules.extend(_string_reaches(rel, tree))
    # Dotted names also name attributes; only real modules count.
    return [module for module in modules if _is_module(module)]


def violations_in_source(rel: str, text: str) -> list[str]:
    """Every private-module reach in one file's source."""
    found = []
    for module in _modules_in_source(rel, text):
        refusal = _refusal(rel, module)
        if refusal and refusal not in found:
            found.append(refusal)
    return found


def _is_module(module: str) -> bool:
    relative = Path(*module.split('.'))
    base = _census.SRC.parent
    return (base / relative).with_suffix('.py').exists() or (base / relative / '__init__.py').exists()


def _checked_files() -> list[Path]:
    roots = [
        *_census.source_python_files(),
        *sorted((_census.REPO / 'tests').rglob('*.py')),
        *sorted((_census.REPO / 'scripts').rglob('*.py')),
    ]
    seen, files = set(), []
    for path in roots:
        if '__pycache__' in path.parts or path in seen:
            continue
        seen.add(path)
        files.append(path)
    return files


@functools.cache
def _repository_reaches() -> dict[str, tuple[str, ...]]:
    """Every checked file's reached modules, scanned once for the whole module."""
    reaches = {}
    for path in _checked_files():
        rel = path.relative_to(_census.REPO).as_posix()
        reaches[rel] = tuple(_modules_in_source(rel, path.read_text(encoding='utf-8')))
    return reaches


def test_outside_code_imports_only_published_modules():
    problems = []
    for rel, modules in _repository_reaches().items():
        for module in modules:
            refusal = _refusal(rel, module)
            if refusal and refusal not in problems:
                problems.append(refusal)
    assert problems == [], '\n'.join(problems)


def test_listed_modules_exist_and_each_internal_is_still_reached():
    """The lists name real modules, and an internal its tests and the eval harness no longer reach
    leaves the list: it only shrinks."""
    for published in PUBLIC_MODULES.values():
        assert all(_is_module(module) for module in published), sorted(published)
    reached = {module for rel, modules in _repository_reaches().items() if rel.startswith(TEST_IMPORTERS)
               for module in modules}
    for package, internals in TEST_INTERNALS.items():
        assert not internals & PUBLIC_MODULES[package]
        assert all(_is_module(module) for module in internals), sorted(internals)
        assert internals <= reached, f'no longer reached, remove from the list: {sorted(internals - reached)}'
    reaches = _repository_reaches()
    for module, tests in FAULT_TEST_INTERNALS.items():
        assert _is_module(module) and not any(module in listed for listed in PUBLIC_MODULES.values()), module
        for rel, failure in tests.items():
            assert rel.startswith('tests/') and failure, rel
            assert module in reaches.get(rel, ()), f'{rel} no longer reaches {module}; remove it from the list'


@pytest.mark.parametrize(
    ('rel', 'source'),
    [
        ('src/daecore/cli/example.py', 'from daecore.memory.canonical.correction.rows import read_operation\n'),
        ('src/daecore/cli/example.py', 'from daecore.config.loader import load_config\n'),
        ('src/daecore/cli/example.py', 'def f():\n    from daecore.config import loader\n'),
        ('src/daecore/cli/example.py', 'from ..config.schema import Config\n'),
        ('src/daecore/cli/example.py', 'import daecore.config as c\nloader = c.loader\n'),
        ('src/daecore/cli/example.py', 'import daecore.config\ndaecore.config.loader.load_config()\n'),
        ('src/daecore/cli/example.py', "from daecore import config\ngetattr(config, 'loader')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('.loader', package='daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module(name='.loader', package='daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('..config.loader', 'daecore.cli')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('..config.loader', __package__)\n"),
        ('src/daecore/cli/example.py', "__import__('daecore.config', fromlist=['loader'])\n"),
        ('src/daecore/cli/example.py', "__import__('daecore.config', globals(), locals(), ['loader'])\n"),
        ('src/daecore/cli/example.py', "__import__('config.loader', globals(), locals(), [], 2)\n"),
        ('src/daecore/cli/example.py', "__import__('', globals(), locals(), ['config.loader'], 2)\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('.loader', *(), package='daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module(*('.loader', 'daecore.config'))\n"),
        ('src/daecore/cli/example.py', "importlib.import_module(**{'name': '.loader', 'package': 'daecore.config'})\n"),
        ('src/daecore/cli/example.py', "from importlib import import_module as load\nload('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "load = __import__\nload('daecore.config', fromlist=['loader'])\n"),
        ('src/daecore/cli/example.py', "importlib.import_module(f'.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('.' + 'loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('..config.loader', __spec__.parent)\n"),
        ('src/daecore/cli/example.py', "getattr(importlib, 'import_module')('.loader', 'daecore.config')\n"),
        ('tests/cli/test_example.py', "mock.patch('daecore.config.' + 'loader.load_config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module(*(*('.loader',), 'daecore.config'))\n"),
        ('src/daecore/cli/example.py', "importlib.import_module(**{**{'name': '.loader'}, 'package': 'daecore.config'})\n"),
        ('src/daecore/cli/example.py',
         "importlib.import_module(**{'name': 'daecore.config', 'name': '.loader', 'package': 'daecore.config'})\n"),
        ('src/daecore/cli/example.py',
         "from importlib import import_module as load\ncall = load\ncall('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "__import__('config.loader', globals(), locals(), ['*'], +2)\n"),
        ('src/daecore/cli/example.py', "__import__('loader', {'__package__': 'daecore.config'}, None, ['*'], 1)\n"),
        ('src/daecore/cli/example.py', "__import__('loader', {'__name__': 'daecore.config.example'}, None, [], 1)\n"),
        ('src/daecore/cli/example.py', "__import__('daecore.config', fromlist=[*('loader',)])\n"),
        ('src/daecore/cli/example.py', "__import__('daecore.config', fromlist=(*['loader'],))\n"),
        ('src/daecore/cli/example.py', 'exec("from ..config import loader")\n'),
        ('src/daecore/cli/example.py', 'exec("exec(\'from daecore.config import loader\')")\n'),
        ('src/daecore/cli/example.py',
         "from importlib import import_module\nload, other = import_module, 1\nload('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "load: object = importlib.import_module\nload('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "(load := importlib.import_module)('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "from importlib import *\nimport_module('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "load = getattr(importlib, 'import_module')\nload('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py',
         "(load,), other = (importlib.import_module,), 1\nload('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "load, *other = importlib.import_module, 1\nload('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "*(load,), = (importlib.import_module,)\nload('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py',
         "*[load, other], = (importlib.import_module, 1)\nload('.loader', 'daecore.config')\n"),
        ('tests/architecture/test_baseline_renames.py', "importlib.import_module('daecore.config.loader')\n"),
        ('src/daecore/cli/example.py', "pkgutil.resolve_name('daecore.config:loader')\n"),
        ('tests/config/test_example.py', "mock.patch('daecore.config.loader.load_config')\n"),
        ('tests/cli/test_example.py', "CODE = 'import daecore.config.authority'\n"),
        ('tests/cli/test_example.py', "CODE = '''\n    from daecore.config import loader\n'''\n"),
        ('tests/architecture/test_baseline_renames.py', 'from daecore.config.loader import load_config\n'),
        ('src/daecore/daemon/example.py', 'from daecore.config.assurance import assurance_declarations\n'),
        ('src/daecore/assurance/example.py', 'from daecore.config.assurance import assurance_declarations\n'),
        ('src/daecore/cli/example.py', 'from daecore.retrieval.build.pipeline import open_candidate\n'),
        ('scripts/example.py', 'from daecore.retrieval.build.pipeline import open_candidate\n'),
        ('tests/indexing/test_example.py', 'from daecore.retrieval.document_projection import document_for_reader\n'),
        ('tests/memory/test_example.py', 'from daecore.memory.native_import.mapping import assign_native_identities\n'),
        ('tests/memory/test_example.py',
         "monkeypatch.setattr('daecore.memory.canonical.mirror_evidence.observe_mirror_presence', f)\n"),
        ('src/daecore/sync/example.py', 'from daecore.memory.native_import import discovery\n'),
        ('src/daecore/memory/example.py', 'from daecore.memory.native_import.mapping import assign_native_identities\n'),
        ('src/daecore/memory/example.py', 'def f():\n    from .native_import import discovery\n'),
        ('tests/transfer/test_example.py', 'from daecore.memory.assurance_provider import MemoryLifecycleProvider\n'),
        ('src/daecore/cli/example.py', 'from daecore.storage.database.encrypted import open_encrypted_db\n'),
        ('src/daecore/storage/index/example.py', 'from daecore.storage.database.encrypted import open_encrypted_db\n'),
        ('eval/example.py', 'from daecore.storage.database import encrypted\n'),
        ('tests/memory/test_example.py', 'from daecore.storage.database import fs_safety\n'),
        ('tests/storage/test_fs_safety.py', 'from daecore.storage.database import read_pool\n'),
        ('tests/storage/test_encrypted_open.py', 'from daecore.storage.database import fs_safety\n'),
        ('tests/storage/test_example.py', 'from daecore.storage.index.shared_objects import SharedObjects\n'),
        ('tests/storage/test_snapshot_digest_layout.py',
         'from daecore.storage.index.shared_objects import SharedObjects\n'),
        ('src/daecore/memory/example.py', 'from daecore.storage.index.shared_objects import SharedObjects\n'),
        ('tests/memory/test_example.py',
         "monkeypatch.setattr('daecore.storage.database.fs_safety.ensure_active_store_fs', f)\n"),
        ('tests/cli/test_example.py', "CODE = 'from daecore.storage.database import encrypted'\n"),
        ('src/daecore/retrieval/example.py', 'from daecore.inference.profile.circuit import note_failure\n'),
        ('tests/server/test_example.py', "monkeypatch.setattr('daecore.inference.profile.state.active_profile', f)\n"),
        ('tests/inference/test_example.py', 'from daecore.inference.batch_geometry import RealizationGeometry\n'),
        ('tests/inference/test_vulkan.py', 'from daecore.inference.batch_geometry import RealizationGeometry\n'),
        ('eval/example.py', 'from daecore.inference.webgpu import registered_devices\n'),
        ('tests/inference/test_example.py', 'from daecore.inference.assurance_provider import placement_failure\n'),
        ('src/daecore/cli/example.py', 'from daecore.daemon.maintenance import adjudication\n'),
        ('tests/daemon/test_example.py',
         'from daecore.daemon.maintenance.adjudication import adjudicate_maintenance_recovery\n'),
        ('src/daecore/cli/example.py', 'from daecore.daemon.runtime._relay import publish_relay\n'),
        ('src/daecore/daemon/example.py', 'from daecore.daemon.runtime import _relay\n'),
        ('tests/doctor/test_example.py', 'from daecore.daemon.assurance_provider import ServiceProbe\n'),
    ],
)
def test_a_private_module_reach_is_refused(rel, source):
    assert violations_in_source(rel, source)


@pytest.mark.parametrize(
    ('rel', 'source'),
    [
        ('src/daecore/cli/example.py', 'from daecore.config import load_config\n'),
        ('src/daecore/cli/example.py', 'import daecore.config as c\nc.load_config()\n'),
        ('src/daecore/cli/example.py', "importlib.import_module('daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('..config', __package__)\n"),
        ('src/daecore/config/example.py', "importlib.import_module('.loader', __package__)\n"),
        # The second list is `locals`; the fromlist is empty.
        ('src/daecore/cli/example.py', "__import__('daecore.config', *(), globals(), ['loader'], [], 0)\n"),
        ('src/daecore/cli/example.py', "importlib.import_module(*names)\n"),
        # The last `name` wins: the interface.
        ('src/daecore/cli/example.py',
         "importlib.import_module(**{'name': '.loader', 'name': 'daecore.config', 'package': 'daecore.config'})\n"),
        # The later `name` replaces the private one, which Python discards, nested mappings included.
        ('src/daecore/cli/example.py',
         "importlib.import_module(**{'name': 'daecore.config.loader', 'name': 'daecore.config'})\n"),
        ('src/daecore/cli/example.py',
         "importlib.import_module(**{**{'name': 'daecore.config.loader'}, 'name': 'daecore.config'})\n"),
        # The literal globals' package anchors the name: `daecore.cli.config.loader` is no module.
        ('src/daecore/cli/example.py', "__import__('config.loader', {'__package__': 'daecore.cli.sub'}, None, [], 2)\n"),
        # Python refuses a relative import without globals, and a level past the top-level package.
        ('src/daecore/cli/example.py', "__import__('config.loader', None, None, [], 2)\n"),
        ('src/daecore/cli/example.py', "__import__('loader', globals(), level=9223372036854775808)\n"),
        # The nested unknown mapping may replace `name`, so the call's target is unknown.
        ('src/daecore/cli/example.py',
         "importlib.import_module(**{'name': '.loader', 'package': 'daecore.config', **{**overrides}})\n"),
        # `load` is rebound, so its call is not an import.
        ('src/daecore/cli/example.py',
         "from importlib import import_module as load\nload = lambda name, package: name\n"
         "load('.loader', 'daecore.config')\n"),
        ('tests/cli/test_example.py', "mock.patch('daecore.config.load_config')\n"),
        ('src/daecore/config/example.py', 'from daecore.config.loader import load_config\n'),
        ('src/daecore/assurance_runtime/example.py', 'from daecore.config.assurance import assurance_declarations\n'),
        ('tests/assurance/test_example.py', 'from daecore.config.assurance import assurance_declarations\n'),
        ('tests/architecture/test_baseline_renames.py', "RENAMES = {'daecore.config.loader': ['x']}\n"),
        ('src/daecore/cli/example.py', 'from daecore.retrieval.searcher import Searcher\n'),
        ('tests/indexing/test_example.py', 'from daecore.retrieval.build.pipeline import open_candidate\n'),
        ('eval/example.py', 'from daecore.retrieval.build.pipeline import open_candidate\n'),
        ('src/daecore/retrieval/example.py', 'from daecore.retrieval.document_projection import document_for_reader\n'),
        ('tests/memory/test_example.py', 'from daecore.memory.native_import import import_native_memory_sources\n'),
        ('tests/memory/test_example.py', 'from daecore.memory.records import schema\n'),
        ('src/daecore/memory/native_import/example.py',
         'from daecore.memory.native_import.mapping import assign_native_identities\n'),
        ('src/daecore/memory/example.py', 'from daecore.memory.native_import import import_native_memory_sources\n'),
        ('tests/assurance/test_example.py', 'from daecore.memory.assurance_provider import MemoryLifecycleProvider\n'),
        ('src/daecore/cli/example.py', 'from daecore.storage.database import open_encrypted_db\n'),
        ('src/daecore/storage/database/example.py', 'from daecore.storage.database.encrypted import open_encrypted_db\n'),
        ('src/daecore/cli/example.py', 'from daecore.storage.index.connections import open_db\n'),
        ('tests/storage/test_fs_safety.py', 'from daecore.storage.database import fs_safety\n'),
        ('tests/storage/test_shared_objects.py', 'from daecore.storage.index.shared_objects import SharedObjects\n'),
        ('src/daecore/retrieval/example.py', 'from daecore.inference.profile import note_failure\n'),
        ('src/daecore/inference/profile/example.py', 'from daecore.inference.profile.circuit import note_failure\n'),
        ('tests/memory/test_example.py', 'from daecore.memory.canonical.correction.rows import read_operation\n'),
        ('tests/inference/test_example.py', 'from daecore.inference.model.registry import RealizationGeometry\n'),
        ('src/daecore/inference/roles/example.py', 'from daecore.inference.batch_geometry import padded_length\n'),
        ('tests/inference/test_vulkan.py', 'from daecore.inference import vulkan\n'),
        ('tests/assurance/test_example.py', 'from daecore.inference.assurance_provider import placement_failure\n'),
        ('src/daecore/cli/example.py', 'from daecore.daemon import spawning\n'),
        ('src/daecore/cli/example.py', 'from daecore.daemon.runtime import current_target\n'),
        ('src/daecore/daemon/example.py', 'from daecore.daemon.maintenance import events\n'),
        ('src/daecore/cli/example.py', 'from daecore.daemon.maintenance import events\n'),
        ('tests/daemon/_recovery_support.py',
         'from daecore.daemon.maintenance.adjudication import adjudicate_maintenance_recovery\n'),
        ('tests/assurance/test_example.py',
         'from daecore.daemon.assurance_provider import BackgroundServicesProvider\n'),
    ],
)
def test_the_interface_and_plugins_stay_reachable(rel, source):
    assert violations_in_source(rel, source) == []
