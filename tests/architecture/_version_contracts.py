"""Executable inventory of Daecore's versioned contracts.

The production constant remains the runtime authority.  This registry records
what kind of promise that constant represents, how incompatible state is
handled, where its behavior is tested, and which product domain owns any later
deepening or retirement.  It deliberately does not duplicate the token's
numeric value.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ContractSpec:
    contract_id: str
    kind: str
    compatibility: str | None
    disposition: str
    test_owner: str | None


def _group(
    *,
    kind: str,
    compatibility: str | None,
    disposition: str,
    test_owner: str | None,
    rows: dict[str, str],
) -> dict[str, ContractSpec]:
    return {
        owner: ContractSpec(
            contract_id=contract_id,
            kind=kind,
            compatibility=compatibility,
            disposition=disposition,
            test_owner=test_owner,
        )
        for owner, contract_id in rows.items()
    }


NAMED_CONTRACTS: dict[str, ContractSpec] = {
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/indexing/build/test_checked_sources.py', rows={
            'src/daecore/retrieval/build/source_selection.py:CAPTURED_SOURCES_SCHEMA_VERSION': 'recovery.checked-sources',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/memory/test_cancellation_authority.py', rows={
            'src/daecore/memory/records/cancellation.py:CANCELLATION_SCHEMA_VERSION': 'memory.cancellation',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/storage/test_documents.py', rows={
            'src/daecore/documents/record_units.py:RECORD_UNITS_SCHEMA_VERSION': 'documents.record-units',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact-with-explicit-legacy-facts', disposition='current',
        test_owner='tests/memory/test_correction_effects.py', rows={
            'src/daecore/memory/records/correction_occurrences.py:CORRECTION_OCCURRENCE_SCHEMA_VERSION':
                'memory.correction-occurrence',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/daemon/test_runtime_use.py', rows={
            'src/daecore/runtime_use.py:RUNTIME_USE_PROTOCOL': 'runtime.process-use',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='current-with-v2-bootstrap', disposition='current',
        test_owner='tests/observability/test_usage.py', rows={
            'src/daecore/observability/usage.py:_SCHEMA_VERSION': 'observability.tool-usage',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/indexing/test_document_extraction.py', rows={
            'src/daecore/document_extraction/result.py:EXTRACTION_CONTRACT_VERSION': 'documents.extraction',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/cli/test_add_command.py', rows={
            'src/daecore/cli/commands/add.py:ADD_SCHEMA_VERSION': 'cli.absorb-result',
        },
    ),
    **_group(
        kind='wire-protocol', compatibility='exact', disposition='current',
        test_owner='tests/relay/test_update_window.py', rows={
            'src/daecore/relay_support/protocol.py:UPDATE_WINDOW_VERSION': 'update.frozen-read',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/inference/test_execution_state.py', rows={
            'src/daecore/inference/_execution_state.py:_QUEUE_SCHEMA':
                'inference.native-execution-queue',
        },
    ),
    **_group(
        kind='semantic-identity', compatibility='exact', disposition='current',
        test_owner='tests/memory/test_citations.py', rows={
            'src/daecore/memory/records/citations.py:EDGE_IDENTITY_SCHEMA': 'memory.edge-identity',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/workspace/test_removal.py', rows={
            'src/daecore/cli/commands/remove.py:REMOVE_SCHEMA_VERSION': 'cli.unregister-result',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/daemon/test_runtime_cleanup.py', rows={
            'src/daecore/daemon/switching.py:_RUNTIME_RETIREMENT_SCHEMA_VERSION': 'runtime.retirement-intent',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/core/test_operation_files.py', rows={
            'src/daecore/operation_files/_records.py:_WORK_SCHEMA_VERSION': 'work.retention-record',
            'src/daecore/operation_files/_records.py:_PUBLICATION_SCHEMA_VERSION': 'work.publication-registry',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/cli/test_core_wheel_cache.py', rows={
            'src/daecore/package_build.py:CORE_IDENTITY_SCHEMA_VERSION': 'runtime.core-identity-record',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/setup/test_setup_record.py', rows={
            'src/daecore/setup/record.py:_SCHEMA_VERSION': 'setup.target-record',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/server/test_watcher_recovery.py', rows={
            'src/daecore/server/watch_queues.py:_GIVEN_UP_SCHEMA': 'watcher.given-up-paths',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/storage/test_janitor.py', rows={
            'src/daecore/storage/janitor/_audit.py:_AUDIT_SCHEMA_VERSION': 'storage.pending-prune-audit',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='current-with-v2-bootstrap', disposition='current',
        test_owner='tests/workspace/test_registry_round_trip.py', rows={
            'src/daecore/workspace/registry.py:REGISTRY_VERSION': 'workspace.registry',
        },
    ),
    **_group(
        kind='semantic-identity', compatibility='golden-vector',
        disposition='current',
        test_owner='tests/workspace/test_registry_round_trip.py', rows={
            'src/daecore/workspace/registry.py:REGISTRY_SIGNATURE_VERSION':
                'workspace.membership-signature',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='current-with-v2-bootstrap', disposition='current',
        test_owner='tests/workspace/test_reattach.py', rows={
            'src/daecore/workspace/reattach.py:SCHEMA_VERSION': 'workspace.reattach-journal',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='current-with-v2-bootstrap', disposition='current',
        test_owner='tests/workspace/test_config_transaction.py', rows={
            'src/daecore/workspace/config_transaction.py:SCHEMA_VERSION':
                'workspace.config-transaction',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/config/test_authority_loader.py', rows={
            'src/daecore/config/authority.py:AUTHORITY_SCHEMA_VERSION':
                'config.authority',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/memory/test_validation.py', rows={
            'src/daecore/schema_versions.py:MEMORY_SCHEMA_VERSION': 'memory.payload',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/storage/test_encrypted_schema.py', rows={
            'src/daecore/memory/canonical/store_schema.py:ENCRYPTED_SCHEMA_VERSION':
                'memory.encrypted-store',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/assurance/test_meta_schema_lifecycle.py', rows={
            'src/daecore/storage/encrypted_meta_schema.py:ENCRYPTED_META_SCHEMA_VERSION':
                'storage.encrypted-meta',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='rebuild', disposition='current',
        test_owner='tests/storage/test_contract_storage.py', rows={
            'src/daecore/schema_versions.py:INDEX_SCHEMA_VERSION': 'retrieval.index',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='rebuild', disposition='current',
        test_owner='tests/storage/test_index_generations.py', rows={
            'src/daecore/storage/index/pointer.py:_POINTER_SCHEMA':
                'retrieval.index-generation-pointer',
            'src/daecore/storage/index/generations.py:_BUILD_PRIORITY_SCHEMA':
                'retrieval.manual-build-priority',
            'src/daecore/storage/index/pointer.py:_ACTIVATION_MARKER_SCHEMA':
                'retrieval.index-generation-activation',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/storage/test_index_diagnostics.py', rows={
            'src/daecore/storage/index/diagnostics.py:SCHEMA': 'retrieval.failed-index-evidence',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/inference/test_execution_profile.py', rows={
            'src/daecore/inference/profile/state.py:_STATE_SCHEMA':
                'inference.execution-profile-state',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='fail-soft-reset', disposition='current',
        test_owner='tests/inference/test_provider_incidents.py', rows={
            'src/daecore/inference/profile/incidents.py:_SCHEMA':
                'inference.provider-circuits',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/inference/test_memory_budget.py', rows={
            'src/daecore/inference/_memory_state.py:_SCHEMA':
                'inference.model-memory',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/daemon/test_daemon_update.py', rows={
            'src/daecore/daemon/update_state.py:UPDATE_STATE_SCHEMA_VERSION':
                'daemon.update-state',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/daemon/test_update_transaction.py', rows={
            'src/daecore/daemon/update_protocol.py:PROTOCOL_VERSION':
                'daemon.update-transaction',
        },
    ),
    **_group(
        kind='wire-protocol', compatibility='exact', disposition='current',
        test_owner='tests/relay/test_protocol.py', rows={
            'src/daecore/relay_support/protocol.py:RELAY_PROTOCOL_VERSION': 'relay.protocol',
        },
    ),
    **_group(
        kind='wire-protocol', compatibility='exact', disposition='current',
        test_owner='tests/relay/test_pidfile.py', rows={
            'src/daecore/relay_support/protocol.py:PIDFILE_SCHEMA': 'daemon.pidfile',
        },
    ),
    **_group(
        kind='wire-protocol', compatibility='exact', disposition='current',
        test_owner='tests/relay/test_health_view.py', rows={
            'src/daecore/relay_support/protocol.py:TICKET_VERSION': 'relay.ticket',
        },
    ),
    **_group(
        kind='wire-protocol', compatibility='exact', disposition='current',
        test_owner='tests/daemon/test_daemon_drain.py', rows={
            'src/daecore/daemon/identity.py:REPLACEMENT_REQUEST_SCHEMA':
                'daemon.replacement-request',
        },
    ),
    **_group(
        kind='wire-protocol', compatibility='exact', disposition='current',
        test_owner='tests/inference/test_accelerator_worker.py', rows={
            'src/daecore/inference/sessions/_accelerator_protocol.py:_PROTOCOL_SCHEMA':
                'inference.accelerator-worker',
        },
    ),
    **_group(
        kind='wire-protocol', compatibility='exact', disposition='current',
        test_owner='tests/relay/test_protocol.py', rows={
            'src/daecore/relay_support/spawn_broker.py:_SPAWN_REQUEST_SCHEMA':
                'relay.spawn-request',
        },
    ),
    **_group(
        kind='wire-protocol', compatibility='exact', disposition='current',
        test_owner='tests/relay/test_spawn_outcomes.py', rows={
            'src/daecore/relay_support/spawn_tracking.py:SPAWN_OUTCOME_SCHEMA_VERSION':
                'daemon.spawn-outcome',
        },
    ),
    **_group(
        kind='machine-output', compatibility='mirrored-exact', disposition='current',
        test_owner='tests/cli/test_reconcile_json_contract.py', rows={
            'src/daecore/cli/commands/drift.py:_DRIFT_JSON_SCHEMA':
                'reconcile.drift-plan',
            'src/daecore/cli/commands/update.py:_DRIFT_PLAN_SCHEMA':
                'reconcile.drift-plan',
        },
    ),
    **_group(
        kind='machine-output', compatibility='mirrored-exact', disposition='current',
        test_owner='tests/daemon/test_runtime_candidate_validation.py', rows={
            'src/daecore/server/candidate_check.py:CANDIDATE_CHECK_SCHEMA':
                'update.candidate-check',
            'src/daecore/daemon/update.py:_CANDIDATE_CHECK_SCHEMA':
                'update.candidate-check',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/cli/test_status_doctor_json_contract.py', rows={
            'src/daecore/status/snapshot.py:STATUS_SCHEMA_VERSION': 'cli.status-result',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/cli/test_remember_command.py', rows={
            'src/daecore/cli/commands/memory/remember.py:REMEMBER_RESULT_SCHEMA_VERSION':
                'cli.remember-result',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/cli/test_search_command.py', rows={
            'src/daecore/cli/commands/retrieval/search.py:SEARCH_JSON_SCHEMA_VERSION': 'cli.search-result',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/cli/test_memory_reclassify.py', rows={
            'src/daecore/cli/commands/memory/reclassify.py:'
            'RECLASSIFY_RESULT_SCHEMA_VERSION': 'cli.reclassify-result',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/cli/test_cli_memory.py', rows={
            'src/daecore/cli/commands/memory/verbs.py:REVERT_RESULT_SCHEMA_VERSION': 'cli.revert-result',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/cli/test_cli_memory_correct.py', rows={
            'src/daecore/cli/commands/memory/verbs.py:CORRECT_RESULT_SCHEMA_VERSION': 'cli.correct-result',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/cli/test_memory_health.py', rows={
            'src/daecore/status/memory_health.py:MEMORY_HEALTH_SCHEMA_VERSION': 'cli.memory-health-result',
        },
    ),
    **_group(
        kind='semantic-identity', compatibility='digest-identity', disposition='current',
        test_owner='tests/agent_use/test_capabilities.py', rows={
            'src/daecore/agent_use/capabilities.py:'
            'CAPABILITY_CATALOG_DIGEST_SCHEMA_VERSION':
                'agent-use.capability-catalog-digest',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/server/test_capability_resource.py', rows={
            'src/daecore/agent_use/capabilities.py:CAPABILITY_RESOURCE_SCHEMA_VERSION':
                'agent-use.capability-resource',
            'src/daecore/agent_use/capabilities.py:TOOL_CONTRACT_VERSION':
                'agent-use.tool-contract',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/inference/test_execution_profile.py', rows={
            'src/daecore/inference/profile/__init__.py:PROFILE_STATUS_SCHEMA':
                'inference.profile-status',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/resources/test_resources.py', rows={
            'src/daecore/resources/__init__.py:RESOURCE_SCHEMA_VERSION': 'resources.observation',
        },
    ),
    **_group(
        kind='semantic-identity', compatibility='golden-vector', disposition='current',
        test_owner='tests/indexing/build/test_contract.py', rows={
            'src/daecore/inference/model/registry.py:EMBEDDING_CONTRACT_VERSION':
                'retrieval.embedding-contract',
            'src/daecore/parsers/__init__.py:PARSER_CONTRACT_VERSION':
                'retrieval.parser-contract',
            'src/daecore/chunking/contract.py:CHUNKING_CONTRACT_VERSION':
                'retrieval.chunking-contract',
            'src/daecore/chunking/contract.py:GEOMETRY_VERSION':
                'retrieval.chunking-geometry',
            'src/daecore/documents/text.py:RESOLVER_CONTRACT_VERSION':
                'retrieval.document-resolver-contract',
            'src/daecore/memory/index_projection.py:PROJECTION_CONTRACT_VERSION':
                'memory.projection-contract',
            'src/daecore/memory/index_projection.py:MEMORY_GEOMETRY_VERSION':
                'memory.projection-geometry',
            'src/daecore/storage/index/schema.py:PROJECTION_IDENTITY_SCHEMA':
                'retrieval.projection-identity',
            'src/daecore/storage/index/schema.py:PROJECTION_VERSION':
                'retrieval.corpus-projection',
        },
    ),
    **_group(
        kind='semantic-validator', compatibility='exact', disposition='current',
        test_owner='tests/memory/test_validation.py', rows={
            'src/daecore/memory/records/schema.py:MEMORY_RECORD_VALIDATOR_REVISION':
                'memory.record-validator',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='rebuild', disposition='current',
        test_owner='tests/memory/test_memory_bodies_are_not_references.py', rows={
            'src/daecore/memory/canonical/backend.py:DURABLE_REFERENCE_INDEX_REVISION':
                'memory.durable-reference-index',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/inference/test_model_assets.py', rows={
            'src/daecore/inference/model/assets.py:BUNDLE_SENTINEL_SCHEMA':
                'model.bundle-sentinel',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/inference/test_model_cache_ownership.py', rows={
            'src/daecore/inference/model/cache/_records.py:_LEASE_SCHEMA': 'model.runtime-lease',
            'src/daecore/inference/model/cache/_records.py:_ABSENCE_SCHEMA':
                'model.runtime-absence',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/indexing/build/test_contract.py', rows={
            'src/daecore/retrieval/build/contract.py:BUILD_STATE_VERSION':
                'retrieval.build-contract',
            'src/daecore/retrieval/build/state.py:_FINALIZED_BUILD_RECEIPT_VERSION':
                'retrieval.final-build-receipt',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/memory/test_projection_outbox.py', rows={
            'src/daecore/memory/projection_outbox.py:QUERY_WITHDRAWAL_SCHEMA_VERSION':
                'memory.query-withdrawal-journal',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/memory/test_native_import_lifecycle.py', rows={
            'src/daecore/memory/consent.py:CONSENT_SCHEMA_VERSION':
                'memory.native-import-consent',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/memory/test_continuity_provenance.py', rows={
            'src/daecore/memory/records/continuity_provenance.py:CONTINUITY_PROVENANCE_SCHEMA':
                'memory.continuity-provenance',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/cli/test_sync_identity.py', rows={
            'src/daecore/sync/discovery.py:DISCOVERY_SCHEMA_VERSION':
                'sync.native-discovery',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/memory/test_erasure_ledger.py', rows={
            'src/daecore/memory/canonical/erasure_ledger.py:ERASURE_LEDGER_SCHEMA_VERSION':
                'memory.erasure-ledger',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/cli/test_cli_forget.py', rows={
            'src/daecore/cli/commands/forget.py:FORGET_RESULT_SCHEMA_VERSION':
                'cli.forget-result',
        },
    ),
    **_group(
        kind='machine-output', compatibility='exact', disposition='current',
        test_owner='tests/cli/test_sync_command.py', rows={
            'src/daecore/sync/result.py:SYNC_RESULT_SCHEMA_VERSION':
                'cli.sync-result',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility=None, disposition='source-sync',
        test_owner=None, rows={
            'src/daecore/config/schema.py:SOURCE_CONFIG_SCHEMA_VERSION':
                'config.source-payload',
            'src/daecore/config/authority.py:POLICY_HASH_SCHEMA':
                'config.workspace-policy-identity',
            'src/daecore/config/authority.py:GLOBAL_CORPUS_POLICY_SCHEMA':
                'config.global-corpus-policy-identity',
            'src/daecore/config/authority.py:GEOMETRY_IDENTITY_SCHEMA':
                'config.geometry-identity',
            'src/daecore/classifier_installation.py:INSTALLATION_SCHEMA_VERSION':
                'inference.classifier-installation',
            'src/daecore/daemon/sync_policy.py:SYNC_POLICY_SCHEMA_VERSION':
                'daemon.sync-policy',
            'src/daecore/retrieval/build/discovery.py:_DISCOVERY_INVENTORY_SCHEMA':
                'retrieval.discovery-inventory',
            'src/daecore/retrieval/workspace_resolution.py:_WORKSPACE_MANIFEST_SCHEMA':
                'retrieval.workspace-source-manifest',
            'src/daecore/corpus_pause.py:SCHEMA_VERSION': 'server.watcher-state',
            'src/daecore/setup/refresh_snapshot.py:_SCHEMA_VERSION':
                'setup.refresh-snapshot',
        },
    ),
    **_group(
        kind='machine-output', compatibility=None, disposition='query-surfaces',
        test_owner=None, rows={
            'src/daecore/retrieval/evidence.py:EVIDENCE_SCHEMA_VERSION':
                'retrieval.evidence-packet',
            'src/daecore/retrieval/contracts.py:RETRIEVAL_REQUEST_SCHEMA_VERSION':
                'retrieval.request',
            'src/daecore/retrieval/contracts.py:RETRIEVAL_RESPONSE_SCHEMA_VERSION':
                'retrieval.response',
            'src/daecore/status/sources.py:SOURCES_SCHEMA_VERSION':
                'sources',
            'src/daecore/memory/evidence_inspection.py:INSPECTION_SCHEMA_VERSION':
                'memory.evidence-inspection',
            'src/daecore/memory/evidence_inspection.py:_CURSOR_VERSION':
                'memory.inspection-cursor',
            'src/daecore/observability/query_log.py:QUERY_RESULT_SCHEMA_VERSION':
                'observability.query-result',
            'src/daecore/retrieval/context_composer.py:CONTEXT_SCHEMA_VERSION':
                'retrieval.context-packet',
            'src/daecore/storage/index/schema.py:INGESTION_REPORT_SCHEMA':
                'retrieval.ingestion-report-identity',
        },
    ),
    **_group(
        kind='machine-output', compatibility=None, disposition='assurance-maintenance',
        test_owner=None, rows={
            'src/daecore/assurance/events.py:EVENT_SCHEMA_VERSION':
                'assurance.event',
            'src/daecore/assurance/intent.py:INTENT_SCHEMA_VERSION':
                'assurance.intent',
            'src/daecore/daemon/drift_state.py:SNAPSHOT_SCHEMA_VERSION':
                'daemon.drift-snapshot',
            'src/daecore/lifecycle_gate.py:_SCHEMA_VERSION':
                'daemon.lifecycle-lease',
            'src/daecore/relay_support/protocol.py:MAINTENANCE_INTENT_SCHEMA_VERSION':
                'daemon.maintenance-intent',
            'src/daecore/daemon/maintenance/records.py:'
            'MAINTENANCE_MANIFEST_SCHEMA_VERSION': 'daemon.maintenance-manifest',
            'src/daecore/daemon/scheduler.py:SCHEDULER_STATE_VERSION':
                'daemon.scheduler-state',
            'src/daecore/doctor/contracts.py:DOCTOR_JSON_SCHEMA_VERSION':
                'doctor.report',
            'src/daecore/health_readiness.py:HEALTH_READINESS_SCHEMA':
                'daemon.health-readiness',
            'src/daecore/observability/semconv.py:SEMCONV_VERSION':
                'observability.semantic-conventions',
            'src/daecore/operations/registry.py:REGISTRY_SCHEMA_VERSION':
                'operations.registry-generation',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility=None, disposition='backup-custody',
        test_owner=None, rows={
            'src/daecore/backup/checkpoint/contracts.py:CHECKPOINT_SCHEMA_VERSION':
                'backup.checkpoint',
            'src/daecore/daemon/relocation_state.py:RELOCATION_STATE_SCHEMA_VERSION':
                'backup.relocation-state',
            'src/daecore/setup/uninstall.py:MANIFEST_SCHEMA': 'setup.uninstall-manifest',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/daemon/test_relocation_recovery.py', rows={
            'src/daecore/daemon/relocation_copy.py:_BACKUP_SCHEMA': 'backup.relocation-copy',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/core/test_home_activation.py', rows={
            'src/daecore/home_activation.py:ACTIVATION_SCHEMA_VERSION': 'backup.home-activation',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact',
        disposition='current',
        test_owner='tests/daemon/test_uninstall_transaction.py', rows={
            'src/daecore/relay_support/protocol.py:UNINSTALL_JOURNAL_SCHEMA_VERSION':
                'setup.uninstall-journal',
        },
    ),
    **_group(
        kind='machine-output', compatibility='additive-only',
        disposition='current',
        test_owner='tests/cli/test_checkpoint_cli.py', rows={
            'src/daecore/cli/commands/memory/backup.py:BACKUP_SCHEMA_VERSION':
                'storage-custody.backup-result',
            'src/daecore/cli/commands/memory/backup.py:RESTORE_SCHEMA_VERSION':
                'storage-custody.restore-result',
        },
    ),
    **_group(
        kind='machine-output', compatibility='additive-only',
        disposition='current',
        test_owner='tests/cli/test_cli_store_output.py', rows={
            'src/daecore/daemon/relocation.py:RELOCATE_SCHEMA_VERSION':
                'storage-custody.relocate-result',
        },
    ),
    # Continuity transfer: the public receive file and the authenticated wire
    # are exchanged between two installations and are read only at exactly
    # their own version; the private request state never leaves the
    # destination; the typed result is the command's machine output.
    **_group(
        kind='transfer-schema', compatibility='exact', disposition='current',
        test_owner='tests/transfer/test_receive_request.py', rows={
            'src/daecore/transfer/contracts.py:RECEIVE_REQUEST_VERSION':
                'transfer.receive-request',
        },
    ),
    **_group(
        kind='transfer-schema', compatibility='exact', disposition='current',
        test_owner='tests/transfer/test_transfer_round_trip.py', rows={
            'src/daecore/transfer/contracts.py:TRANSFER_WIRE_VERSION':
                'transfer.wire',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/transfer/test_receive_request.py', rows={
            'src/daecore/transfer/contracts.py:TRANSFER_STATE_SCHEMA':
                'transfer.request-state',
            'src/daecore/transfer/contracts.py:PUBLICATION_RECEIPT_SCHEMA_VERSION':
                'transfer.publication-receipt',
        },
    ),
    **_group(
        kind='persisted-schema', compatibility='exact', disposition='current',
        test_owner='tests/transfer/test_completion.py', rows={
            'src/daecore/transfer/invitation_cleanup.py:SCHEMA':
                'transfer.invitation-cleanup',
        },
    ),
    **_group(
        kind='machine-output', compatibility='additive-only',
        disposition='current',
        test_owner='tests/transfer/test_transfer_round_trip.py', rows={
            'src/daecore/transfer/contracts.py:TRANSFER_RESULT_SCHEMA_VERSION':
                'transfer.result',
        },
    ),
    **_group(
        kind='evaluation-artifact', compatibility='frozen-artifact',
        disposition='retrieval-evaluation', test_owner=None, rows={
            'src/daecore/admission/cache.py:_SCHEMA':
                'admission.decision-cache',
            'src/daecore/admission/student.py:_SCHEMA': 'admission.student',
            'src/daecore/admission/student.py:_PROVENANCE_SCHEMA':
                'admission.student-provenance',
            'src/daecore/inference/roles/classifier_artifacts.py:ARTIFACT_METADATA_SCHEMA_VERSION':
                'classifier.artifact-metadata',
            'src/daecore/inference/roles/classifier_artifacts.py:GLICLASS_METADATA_SCHEMA_VERSION':
                'classifier.gliclass-metadata',
            'src/daecore/inference/roles/classifier_artifacts.py:GLICLASS_PREPROCESSING_SCHEMA':
                'classifier.preprocessing',
            'src/daecore/inference/roles/classifier_artifacts.py:TAU_VERSION_RECALL_LEANING':
                'classifier.recall-threshold',
            'src/daecore/inference/roles/classifier_artifacts.py:TAU_VERSION_CONTRACT':
                'classifier.contract-threshold',
            'src/daecore/retrieval/build/metrics.py:BUILD_METRICS_SCHEMA_VERSION':
                'evaluation.candidate-build-metrics',
        },
    ),
    **_group(
        kind='external-standard', compatibility='external-negotiation',
        disposition='external', test_owner=None, rows={
            'src/daecore/inference/hardware.py:ONNX_RUNTIME_VERSION':
                'dependency.onnxruntime',
            'src/daecore/inference/hardware.py:VULKAN_PLUGIN_VERSION':
                'dependency.onnxruntime-webgpu-plugin',
            'src/daecore/relay_support/transport.py:_MCP_PROTOCOL_VERSION':
                'external.mcp-host-protocol',
            'src/daecore/relay_support/http_transport.py:_DAEMON_MCP_PROTOCOL_VERSION':
                'external.mcp-daemon-protocol',
        },
    ),
}


NON_CONTRACT_NAMED_VALUES: dict[str, str] = {
    'src/daecore/agent_use/capabilities.py:RESULT_CONTRACTS_URI':
        'discovery address; TOOL_CONTRACT_VERSION owns the public input/result revision',
    'src/daecore/memory/canonical/_revisions.py:_MAX_REVISION': 'per-record counter ceiling, not a format version',
    'src/daecore/server/tools/_arguments.py:MemoryRevision': 'input type for an opaque reviewed-state token',
    'src/daecore/server/tools/_arguments.py:ReplacementRevision': 'input type for an existing replacement token',
    'src/daecore/_version.py:__version__': 'package release identity',
    'src/daecore/assurance/events.py:_VERSION_FIELDS': 'field-name set',
    'src/daecore/assurance/events.py:_VERSION': 'validation regex',
    'src/daecore/cli/machine.py:CONTRACTED': 'command classification set',
    'src/daecore/cli/machine.py:DIRECT_CONTRACTED': 'command classification set',
    'src/daecore/config/authority.py:_GLOBAL_TABLE_SCHEMA': 'field schema registry',
    'src/daecore/inference/roles/classifier_artifacts.py:TAU_CONTRACT': 'threshold table',
    'src/daecore/inference/profile/registry.py:COMPATIBILITY_CONTRACTS':
        'compatibility registry',
    'src/daecore/memory/canonical/_facet_labels.py:LABEL_REVISION_KEY': 'field name',
    'src/daecore/memory/canonical/_rows.py:_RECORD_REVISION_KEY': 'field name',
    'src/daecore/memory/canonical/_rows.py:_ACTIVITY_REVISION_KEY': 'field name',
    'src/daecore/memory/canonical/_rows.py:_QUERY_REVISION_KEY': 'field name',
    'src/daecore/memory/canonical/store_schema.py:_CONTRACT_CHECK': 'SQL check expression',
    'src/daecore/memory/records/contracts.py:REVISION_TOKEN_WIDTH': 'token width',
    'src/daecore/storage/index/search_atoms.py:_ADVANCE_SEARCH_REVISION': 'SQL mutation statement',
    'src/daecore/storage/index/search_atoms.py:_SCHEMA_CONTRACTS': 'schema object registry',
    'src/daecore/storage/index/document_state.py:_CONTRACTS': 'schema object registry',
    'src/daecore/observability/semconv.py:LOG_SCHEMAS': 'schema registry',
    'src/daecore/observability/usage.py:_SCHEMA': 'SQL DDL',
    'src/daecore/retrieval/build/state.py:_BUILD_PUBLICATION_SCHEMA': 'SQL DDL',
    'src/daecore/retrieval/build/state.py:_SCHEMA': 'SQL DDL',
    'src/daecore/sentinel/ownership.py:_VERSION_FRAGMENT': 'validation regex fragment',
    'src/daecore/setup/merge/json_patch.py:SETUP_VERSION_KEY': 'JSON field name',
}


ANONYMOUS_IDENTITY_DISPOSITIONS: dict[str, str] = {
    'embeddinggemma-300m-memory-ft-v2-fp32.query-fp32.v1': 'current',
    'daecore.acceleration-assurance.v1': 'assurance-maintenance',
    'daecore.admission-decision-input.v1': 'retrieval-evaluation',
    'daecore.admission-decision-route.v1': 'retrieval-evaluation',
    'daecore.admission-runtime.v1': 'retrieval-evaluation',
    'daecore.append-only-event-subject-invalid.v2': 'assurance-maintenance',
    'daecore.append-only-event-subject.v2': 'assurance-maintenance',
    'daecore.assurance-controller-subject.v1': 'assurance-maintenance',
    'daecore.deep-subject.v2': 'assurance-maintenance',
    'daecore.deep-unsealed-subject.v1': 'assurance-maintenance',
    'daecore.embed-model.v1': 'current',
    'daecore.encryption-assurance-subject.v2': 'assurance-maintenance',
    'daecore.host-assurance.v1': 'assurance-maintenance',
    'daecore.memory-assurance-subject.v2': 'assurance-maintenance',
    'daecore.model-artifact-manifest.v1': 'current',
    'daecore.model-assurance.v1': 'assurance-maintenance',
    'daecore.model-bundle-verified.v2': 'current',
    'daecore.recovery-assurance-subject.v1': 'backup-custody',
    'daecore.rerank-passage-geometry.v1': 'retrieval-evaluation',
    'daecore.rerank-ranking-contract.v1': 'retrieval-evaluation',
    'daecore.rerank-serving-realization.v2': 'retrieval-evaluation',
    'daecore.retrieval-assurance-subject.v2': 'assurance-maintenance',
    'daecore.runtime-assurance-subject.v1': 'assurance-maintenance',
    'daecore.service-assurance-subject.v1': 'assurance-maintenance',
    'daecore.storage-assurance-subject.v3': 'assurance-maintenance',
    'daecore.transport-assurance-subject.v1': 'assurance-maintenance',
    'daecore.transfer.session.v1': 'current',
    'daecore.transfer.converted-creation.v1': 'current',
    'daecore.transfer.absorbed-native.v1': 'current',
    'qrel-target.corpus-passage.v1': 'retrieval-evaluation',
    'qrel-target.corpus.v1': 'retrieval-evaluation',
    'qrel-target.memory.v1': 'retrieval-evaluation',
    'query_result_withdrawal.v1.': 'current',
}

ANONYMOUS_IDENTITY_TEST_OWNERS: dict[str, str] = {
    'embeddinggemma-300m-memory-ft-v2-fp32.query-fp32.v1': 'tests/inference/test_release_models.py',
    'daecore.embed-model.v1': 'tests/inference/test_model_registry.py',
    'daecore.model-artifact-manifest.v1': 'tests/inference/test_model_assets.py',
    'daecore.model-bundle-verified.v2': 'tests/inference/test_model_assets.py',
    'daecore.transfer.session.v1': 'tests/transfer/test_transfer_round_trip.py',
    'daecore.transfer.converted-creation.v1': 'tests/transfer/test_transfer_conversion.py',
    'daecore.transfer.absorbed-native.v1': 'tests/transfer/test_transfer_conversion.py',
    'query_result_withdrawal.v1.': 'tests/memory/test_projection_outbox.py',
}


@dataclass(frozen=True, slots=True)
class LiteralSpec:
    count: int
    disposition: str
    test_owner: str | None = None


@dataclass(frozen=True, slots=True)
class LiteralExclusion:
    count: int
    reason: str


def _literal_group(
    *, disposition: str, rows: dict[str, int], test_owner: str | None = None,
) -> dict[str, LiteralSpec]:
    return {
        site: LiteralSpec(
            count=count,
            disposition=disposition,
            test_owner=test_owner,
        )
        for site, count in rows.items()
    }


VERSION_LITERAL_CONTRACTS: dict[str, LiteralSpec] = {
    **_literal_group(disposition='cli-finalization', test_owner='tests/cli/test_core_readme_reuse.py', rows={
        # Exact-version manifest binds compiled inputs to the cached wheel digest.
        'src/daecore/package_build.py:reader:schema=1': 1,
        'src/daecore/package_build.py:writer:schema=1': 1,
    }),
    **_literal_group(disposition='cli-finalization', test_owner='tests/packaging/test_core_build_environment.py', rows={
        # Optional native-build timing diagnostics; unknown versions are ignored.
        'src/daecore/cli/update_build.py:reader:schema=1': 1,
    }),
    **_literal_group(disposition='assurance-maintenance', rows={
        'src/daecore/assurance/catalog.py:default:schema_version=2': 1,
        'src/daecore/assurance/contracts.py:reader:declaration_version=1': 1,
        'src/daecore/assurance/control.py:constructor:declaration_version=1': 1,
        "src/daecore/assurance/control_provider.py:default:provider_version='1'": 1,
        'src/daecore/backup/assurance.py:constructor:declaration_version=1': 1,
        "src/daecore/backup/checkpoint/provider.py:default:provider_version='2'": 1,
        'src/daecore/config/assurance.py:constructor:declaration_version=1': 1,
        'src/daecore/daemon/assurance.py:constructor:declaration_version=1': 1,
        "src/daecore/daemon/assurance_provider.py:default:provider_version='1'": 2,
        "src/daecore/daemon/assurance_provider.py:default:provider_version='3'": 1,
        'src/daecore/daemon/maintenance/adjudication.py:writer:schema_version=1': 3,
        'src/daecore/daemon/maintenance/decisions.py:writer:schema_version=1': 3,
        "src/daecore/daemon/maintenance/identity.py:constructor:schema_version='absent'": 1,
        "src/daecore/daemon/maintenance/identity.py:constructor:schema_version='locked'": 1,
        "src/daecore/daemon/maintenance/identity.py:constructor:schema_version='unreadable'": 1,
        'src/daecore/daemon/maintenance/manifest.py:reader:descriptor_schema_version=0': 1,
        'src/daecore/daemon/maintenance/verification.py:writer:schema_version=1': 1,
        "src/daecore/doctor/runner.py:default:provider_version='1'": 1,
        'src/daecore/inference/assurance.py:constructor:declaration_version=1': 2,
        "src/daecore/inference/assurance_provider.py:default:provider_version='1'": 2,
        'src/daecore/memory/assurance.py:constructor:declaration_version=1': 1,
        "src/daecore/memory/assurance_provider.py:default:provider_version='6'": 1,
        'src/daecore/observability/assurance.py:constructor:declaration_version=1': 1,
        "src/daecore/observability/assurance_provider.py:default:provider_version='3'": 1,
        'src/daecore/operations/contract.py:default:schema_version=1': 1,
        'src/daecore/operations/recovery_contracts.py:writer:schema_version=1': 2,
        'src/daecore/daemon/refresh_recovery.py:writer:schema_version=1': 2,
        'src/daecore/retrieval/assurance.py:constructor:declaration_version=1': 1,
        "src/daecore/retrieval/assurance_provider.py:default:provider_version='3'": 1,
        'src/daecore/setup/assurance.py:constructor:declaration_version=1': 1,
        "src/daecore/setup/assurance_provider.py:default:provider_version='5'": 1,
        'src/daecore/storage/assurance.py:constructor:declaration_version=1': 1,
        "src/daecore/storage/assurance_provider.py:default:provider_version='2'": 2,
    }),
    **_literal_group(disposition='backup-custody', rows={
        'src/daecore/backup/checkpoint/inspection.py:reader:version=1': 1,
        'src/daecore/backup/checkpoint/restore.py:writer:schema_version=1': 2,
        'src/daecore/backup/checkpoint/verify.py:reader:version=1': 1,
        'src/daecore/backup/core.py:writer:schema_version=1': 1,
        'src/daecore/daemon/relocation.py:writer:schema_version=1': 3,
        'src/daecore/operations/rollback_snapshot.py:reader:schema_version=1': 1,
        'src/daecore/security/key_material/_records.py:reader:version=1': 2,
        'src/daecore/security/key_material/_records.py:writer:version=1': 2,
    }),
    **_literal_group(disposition='query-surfaces', rows={
        'src/daecore/server/return_credit.py:writer:schema_version=1': 1,
        'src/daecore/retrieval/prefix_selection.py:reader:schema=1': 1,
        # Catalog envelope and semantic policy digest each own a schema-1 input.
        # The exact-bound calibration payload is schema 3; predecessor payloads refuse.
        'src/daecore/retrieval/prefix_selection.py:writer:schema=1': 2,
        'src/daecore/retrieval/prefix_selection.py:reader:schema=3': 1,
        'src/daecore/retrieval/prefix_selection.py:writer:schema=3': 1,
        'src/daecore/observability/semconv.py:reader:version=2': 1,
        'src/daecore/server/application.py:writer:schema_version=1': 1,
        'src/daecore/server/application.py:writer:schema_version=2': 1,
        # The index statistics resource shows its index time as a local timestamp from schema 3.
        'src/daecore/server/application.py:writer:schema_version=3': 2,
    }),
    **_literal_group(disposition='retrieval-evaluation', rows={
        "src/daecore/inference/roles/classifier_artifacts.py:constructor:classifier_version='gliclass-std-base-v3-daecore-5facet-qint8-v2'": 1,
        "src/daecore/inference/roles/classifier_artifacts.py:constructor:revision='53b5e08867ff92abd5515a267184fdfbe83a9708'": 1,
        "src/daecore/inference/roles/classifier_artifacts.py:default:classifier_version=''": 1,
        "src/daecore/inference/roles/lora_reranker.py:constructor:revision='f037e4840872b0cc83ce995e14b7fec52d3c4dde'": 1,
        "src/daecore/inference/model/registry.py:constructor:revision='6ca39f135a487199694dee9a11a5be944bfe8348'": 1,
        "src/daecore/inference/profile/registry.py:constructor:revision='6ca39f135a487199694dee9a11a5be944bfe8348'": 1,
    }),
    **_literal_group(disposition='source-sync', rows={
        'src/daecore/daemon/refresh.py:writer:schema_version=1': 4,
        'src/daecore/config/application.py:reader:schema_version=1': 1,
        'src/daecore/config/application.py:writer:schema_version=1': 2,
        'src/daecore/setup/plan_file.py:default:version=1': 1,
        'src/daecore/setup/plan_file.py:reader:version=1': 1,
    }),
    **_literal_group(disposition='transfer', rows={
        # Publication refusal evidence, and successful normal/recovery evidence.
        'src/daecore/transfer/publish.py:writer:schema_version=1': 1,
        'src/daecore/transfer/completion.py:writer:schema_version=1': 2,
        # The journal-bound rollback manifest.
        'src/daecore/transfer/recovery.py:writer:schema_version=1': 1,
    }),
    **_literal_group(disposition='external', rows={
        "src/daecore/relay_support/transport.py:writer:version='0'": 1,
    }),
}


NON_CONTRACT_LITERAL_SITES: dict[str, LiteralExclusion] = {
    'src/daecore/storage/index/diagnostics.py:reader:schema_version=1': LiteralExclusion(
        1, 'positive schema ordinal recorded by a past verifier, not a version-specific index reader',
    ),
    "src/daecore/server/reads/_exact_population.py:writer:classifier_version='classifier_version'": LiteralExclusion(
        1, 'SQL column alias, not a serialized classifier version',
    ),
    "src/daecore/server/reads/_exact_population.py:writer:tau_version='tau_version'": LiteralExclusion(
        1, 'SQL column alias, not a serialized threshold version',
    ),
    'src/daecore/observability/usage.py:reader:version=0': LiteralExclusion(
        1, 'uninitialized SQLite database sentinel',
    ),
    "src/daecore/daemon/profile_setup.py:reader:version='+'": LiteralExclusion(
        1, 'local-version string inspection',
    ),
    'src/daecore/workspace/registry.py:default:availability_revision=0': LiteralExclusion(
        1, 'mutable workspace observation counter, not a format version',
    ),
    'src/daecore/workspace/registry.py:reader:availability_revision=0': LiteralExclusion(
        1, 'mutable workspace observation counter, not a format version',
    ),
    'src/daecore/retrieval/candidate_cache.py:reader:canonical_revision=0': LiteralExclusion(
        1, 'lower bound of a mutable memory change counter, not a format version',
    ),
    'src/daecore/retrieval/searcher.py:reader:canonical_revision=0': LiteralExclusion(
        3, 'mutable memory change counter; zero denotes no canonical reader',
    ),
    'src/daecore/memory/canonical/backend.py:reader:revision=0': LiteralExclusion(
        count=1,
        reason='absence sentinel before the named reference-index rebuild revision',
    ),
    'src/daecore/assurance/intent.py:constructor:revision=0': LiteralExclusion(
        1, 'mutable registry revision default',
    ),
    'src/daecore/assurance/intent.py:reader:revision=0': LiteralExclusion(
        1, 'mutable registry revision default',
    ),
    "src/daecore/cli/commands/update.py:reader:target_version='+'": LiteralExclusion(
        1, 'local-version string inspection',
    ),
    "src/daecore/setup/bootstrap/apply.py:default:runtime_version='unverified'": (
        LiteralExclusion(1, 'unknown-version state marker')
    ),
}


ALLOWED_DISPOSITIONS = frozenset({
    'assurance-maintenance',
    'backup-custody',
    'cli-finalization',
    'current',
    'current-digest-input',
    'external',
    'query-surfaces',
    'retrieval-evaluation',
    'source-sync',
    'transfer',
})
