"""One production provider set shared by Doctor and periodic monitoring."""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.assurance.campaign import (
    CampaignEstimate,
    CampaignProviderAdapter,
    digest_identity,
    path_identity,
    sqlite_wal_identity,
)
from daecore.assurance.providers import ObservationUnavailable, ProviderRegistry


@dataclass(frozen=True, slots=True)
class AssuranceProviderSet:
    observations: ProviderRegistry
    campaign: ProviderRegistry
    integrity: Any
    unavailable: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AssuranceRuntimeContext:
    config: Any | None
    workspace_count: int | None


def load_assurance_runtime_context(
    config_override: Any | None = None,
) -> AssuranceRuntimeContext:
    """Resolve non-mutating provider inputs once for every assurance consumer."""
    config = config_override
    if config is None:
        try:
            from daecore.config import load_config

            config = load_config()
        except (OSError, RuntimeError, TypeError, ValueError):
            config = None
    try:
        from daecore.workspace.registry import load_registry

        workspaces = load_registry().enabled_workspaces()
    except (OSError, TypeError, ValueError):
        return AssuranceRuntimeContext(config, None)
    return AssuranceRuntimeContext(config, len(workspaces))


def _path_estimate(
    schema: str,
    paths: tuple[Path, ...],
    *,
    hash_small_files: bool = False,
    normalize_empty_sqlite_wals: bool = False,
) -> CampaignEstimate:
    facts = []
    work = 0
    for path in sorted(paths, key=lambda value: str(value).casefold()):
        identity = (
            sqlite_wal_identity(path)
            if normalize_empty_sqlite_wals and path.name.endswith("-wal")
            else path_identity(
                path,
                hash_content_at_most=1_048_576 if hash_small_files else 0,
            )
        )
        if identity.get("state") == "file":
            work += int(identity.get("size", 0))
        facts.append(
            {
                "ref": hashlib.sha256(
                    str(path.resolve(strict=False)).casefold().encode(
                        "utf-8",
                        errors="surrogatepass",
                    )
                ).hexdigest(),
                "identity": identity,
            }
        )
    return CampaignEstimate(
        identity_digest=digest_identity({"schema": schema, "files": facts}),
        work_units=max(1, work or len(facts)),
        work_unit="bytes" if work else "files",
    )


def _storage_paths(home: Path) -> tuple[Path, ...]:
    from daecore.paths import memory_store_dirs

    paths: list[Path] = []
    for directory in memory_store_dirs(home):
        store = directory / "store.enc"
        paths.extend((store, store.with_name(store.name + "-wal")))
    return tuple(paths)


def _ledger_estimate(ledger: Any, catalog_digest: str) -> CampaignEstimate:
    # Planning identifies the subject without running its proof. The shared
    # integrity owner performs the full chain, projection, and checkpoint
    # verification exactly once when this provider executes.
    head = ledger.head()
    return CampaignEstimate(
        identity_digest=digest_identity(
            {
                "schema": "daecore.assurance-controller-subject.v1",
                "catalog_digest": catalog_digest,
                "ledger_sequence": head.sequence,
                "ledger_hash": head.event_hash,
            }
        ),
        work_units=max(1, head.sequence),
        work_unit="events",
    )


def _private_files(home: Path, config: Any):
    """Doctor's own judgment of who can open Daecore's private files, as the service makes it."""
    from daecore.security.posture import judge_home_posture
    from daecore.setup.assurance_provider import managed_sandbox_grants

    return judge_home_posture(home, config=config, host_sandboxes=managed_sandbox_grants())


def _reserve_unknown(_status: Any) -> bool:
    raise ObservationUnavailable(
        'model_probe_unavailable',
        details=('the settings could not be read, so the GPU reserve is unknown',),
    )


def build_assurance_provider_set(
    *,
    home: Path | str,
    config: Any,
    master: Any,
    ledger: Any,
    catalog: Any,
    checkpoint_engine: Any,
    integrity_owner: Any,
    workspace_count: int | None,
    scratch_root: Path | str | None = None,
    master_supplier: Callable[[], Any] | None = None,
    authority_unavailable: str = 'assurance_record_unavailable',
) -> AssuranceProviderSet:
    """Construct exact registries and refuse catalog/provider drift."""
    from daecore.assurance.control_provider import MonitoringRepairProvider
    from daecore.backup.checkpoint.provider import (
        RecoveryCheckpointProvider,
        RecoverySemanticProvider,
    )
    from daecore.daemon.assurance_provider import (
        BackgroundServicesProvider,
        BackgroundTasksProvider,
        FolderPrivacyProvider,
        HomeFolderProvider,
        LabelingProvider,
        LiveUpdatesProvider,
        McpContinuityProvider,
        MemoryImportsProvider,
        RunningModelsProvider,
        RuntimeConfigurationProvider,
        ServiceReading,
        SettingsFileProvider,
    )
    from daecore.inference.assurance_provider import (
        AccelerationProvider,
        ModelInferenceProvider,
    )
    from daecore.memory.assurance_provider import (
        MemoryLifecycleProvider,
        MemoryReading,
        MemorySearchUpdatesProvider,
        MemoryWordIndexProvider,
    )
    from daecore.observability.assurance_provider import (
        EventSchemaCampaignProvider,
        EventSchemaProvider,
    )
    from daecore.retrieval.assurance_provider import RetrievalProvider
    from daecore.setup.assurance_provider import HostIntegrationsProvider, ModelReportingProvider
    from daecore.storage.assurance_provider import (
        StorageEncryptionProvider,
        StorageIntegrityProvider,
    )

    if config is not None:
        from daecore.inference.memory_budget import pin_gpu_reserve_mb

        pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
    resolved_home = Path(home)
    master_key = bytes(master.key) if master is not None else None
    providers = []
    adapters = []
    unavailable = {}

    def add(provider, *, estimate, action, observe=None):
        providers.append(provider)
        adapters.append(CampaignProviderAdapter(
            provider, estimate=estimate, action=action, observe=observe,
        ))

    def add_campaign(provider, action):
        add(provider, estimate=provider.campaign_estimate, action=action,
            observe=provider.observe_campaign)

    from daecore.relay_support.home_location import home_pointer_path

    add(RuntimeConfigurationProvider(resolved_home),
        estimate=lambda _health: _path_estimate(
            "daecore.runtime-assurance-subject.v2", (resolved_home / "runtime" / "current",),
            hash_small_files=True),
        action="Checking the installed program . . .")
    add(SettingsFileProvider(resolved_home),
        estimate=lambda _health: _path_estimate(
            "daecore.settings-assurance-subject.v1", (resolved_home / "daecore.toml",), hash_small_files=True),
        action="Checking the settings file . . .")
    add(HomeFolderProvider(resolved_home),
        estimate=lambda _health: _path_estimate(
            "daecore.folder-assurance-subject.v1", (home_pointer_path(),), hash_small_files=True),
        action="Checking the Daecore folder . . .")
    if config is not None:
        add_campaign(ModelInferenceProvider(config), "Checking model artifacts . . .")
    else:
        unavailable[ModelInferenceProvider.provider_id] = 'configuration_authority_unreadable'
    # Without settings the operator's GPU reserve is unknown: discovery still
    # reports, but the execution probe would admit against a zero reserve.
    add_campaign(
        AccelerationProvider() if config is not None
        else AccelerationProvider(runtime_verifier=_reserve_unknown),
        "Checking acceleration providers . . .",
    )
    add(StorageEncryptionProvider(resolved_home, master_supplier=(
            master_supplier if master_supplier is not None else lambda: master)),
        estimate=lambda _health: _path_estimate(
            "daecore.encryption-assurance-subject.v2",
            (resolved_home / "meta.enc", resolved_home / "meta.enc-wal"),
            normalize_empty_sqlite_wals=True),
        action="Checking encryption authority . . .")
    storage = StorageIntegrityProvider(resolved_home, config=config)
    add(storage, estimate=lambda _health: _path_estimate(
            "daecore.storage-assurance-subject.v4",
            _storage_paths(resolved_home), normalize_empty_sqlite_wals=True),
        action="Checking encrypted stores . . .", observe=storage.observe_campaign)
    memory_checks = (
        (MemoryLifecycleProvider, "Checking memory links . . ."),
        (MemoryWordIndexProvider, "Checking the exact-word index . . ."),
        (MemorySearchUpdatesProvider, "Checking search updates . . ."),
    )
    if master_key is not None:
        # One inspection of the memory store serves the three checks that judge its parts.
        memory = MemoryReading(resolved_home, master_key)
        for check, action in memory_checks:
            add_campaign(check(memory), action)
    else:
        for check, _action in memory_checks:
            unavailable[check.provider_id] = authority_unavailable
    if master_key is not None and config is not None:
        add_campaign(RetrievalProvider(config, master_key, workspace_count=workspace_count),
                     "Checking retrieval generation . . .")
    else:
        unavailable[RetrievalProvider.provider_id] = (
            authority_unavailable if master_key is None else 'configuration_authority_unreadable')
    # One reading of the running service serves every check that judges a part of it.
    service = ServiceReading(resolved_home)
    service_files = (resolved_home / "daemon.pid", resolved_home / "runtime" / "current")
    for provider, schema, extra, action in (
        (BackgroundServicesProvider(resolved_home, reading=service), "daecore.service-assurance-subject.v2", (),
         "Checking the background service . . ."),
        (RunningModelsProvider(resolved_home, reading=service), "daecore.running-models-assurance-subject.v1", (),
         "Checking running models . . ."),
        (FolderPrivacyProvider(resolved_home, reading=service,
                               inspect=lambda: _private_files(resolved_home, config)),
         "daecore.privacy-assurance-subject.v1", (resolved_home / "daecore.toml",), "Checking folder privacy . . ."),
        (LiveUpdatesProvider(resolved_home, reading=service), "daecore.live-updates-assurance-subject.v1",
         (resolved_home / "watcher-state.json",), "Checking live updates . . ."),
        (LabelingProvider(resolved_home, reading=service), "daecore.labeling-assurance-subject.v1",
         (resolved_home / "classifier-installation.json",), "Checking labeling . . ."),
        (MemoryImportsProvider(resolved_home, reading=service), "daecore.memory-imports-assurance-subject.v1", (),
         "Checking agent memory imports . . ."),
    ):
        paths = (*service_files, *extra)
        add(provider, estimate=lambda _health, schema=schema, paths=paths: _path_estimate(
                schema, paths, hash_small_files=True),
            action=action, observe=provider.observe_campaign)
    tasks = BackgroundTasksProvider(resolved_home)
    add(tasks, estimate=lambda _health: _path_estimate(
            "daecore.tasks-assurance-subject.v1", (resolved_home / "scheduler_state.json",),
            hash_small_files=True),
        action="Checking background tasks . . .", observe=tasks.observe_campaign)
    add(McpContinuityProvider(resolved_home), estimate=lambda _health: _path_estimate(
            "daecore.transport-assurance-subject.v1",
            tuple(sorted(file_probe.path_glob(resolved_home, "mcp_events.jsonl*")))),
        action="Checking transport continuity . . .")
    if ledger is not None and integrity_owner is not None:
        add(MonitoringRepairProvider(integrity_owner),
            estimate=lambda _health: _ledger_estimate(ledger, catalog.digest),
            action="Checking assurance integrity . . .")
    else:
        unavailable[MonitoringRepairProvider.provider_id] = authority_unavailable
    events = EventSchemaProvider(resolved_home)
    providers.append(events)
    adapters.append(EventSchemaCampaignProvider(events, resolved_home))
    host = HostIntegrationsProvider()
    add(host, estimate=host.campaign_estimate, action="Checking host integrations . . .")
    # The recent writes move with every call, so the check pins no files and a
    # new write leaves the identity Doctor pins for it unchanged.
    add(ModelReportingProvider(),
        estimate=lambda _health: _path_estimate("daecore.model-reporting-assurance-subject.v1", ()),
        action="Checking model reporting . . .")
    if ledger is not None and checkpoint_engine is not None and master_key is not None:
        providers.append(RecoveryCheckpointProvider(ledger, checkpoint_engine))
        adapters.append(RecoverySemanticProvider(
            ledger, checkpoint_engine, master_key=master_key, scratch_root=scratch_root))
    else:
        unavailable[RecoveryCheckpointProvider.provider_id] = authority_unavailable

    observations = ProviderRegistry(providers)
    campaign = ProviderRegistry(adapters)
    expected = set(catalog.provider_ids)
    if any(set(registry.ids()) | set(unavailable) != expected for registry in (observations, campaign)):
        raise RuntimeError("production assurance providers differ from the compiled catalog")
    return AssuranceProviderSet(observations, campaign, integrity_owner, unavailable)


__all__ = [
    "AssuranceProviderSet",
    "AssuranceRuntimeContext",
    "build_assurance_provider_set",
    "load_assurance_runtime_context",
]
