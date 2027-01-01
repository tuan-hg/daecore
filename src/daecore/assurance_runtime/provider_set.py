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


def _path_estimate(schema: str, paths: tuple[Path, ...], *, hash_small_files: bool = False,
                   normalize_empty_sqlite_wals: bool = False) -> CampaignEstimate:
    facts = []
    work = 0
    for path in sorted(paths, key=lambda value: str(value).casefold()):
        identity = (
            sqlite_wal_identity(path)
            if normalize_empty_sqlite_wals and path.name.endswith("-wal")
            else path_identity(path, hash_content_at_most=1_048_576 if hash_small_files else 0)
        )
        if identity.get("state") == "file":
            work += int(identity.get("size", 0))
        reference = str(path.resolve(strict=False)).casefold().encode("utf-8", errors="surrogatepass")
        facts.append({"ref": hashlib.sha256(reference).hexdigest(), "identity": identity})
    return CampaignEstimate(
        identity_digest=digest_identity({"schema": schema, "files": facts}),
        work_units=max(1, work or len(facts)),
        work_unit="bytes" if work else "files",
    )


class _Checks:
    """The checks of one home as they are added, each for monitoring and for Doctor, and why others cannot run."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self.observations: list[Any] = []
        self.campaign: list[Any] = []
        self.unavailable: dict[str, str] = {}

    def add(self, provider: Any, *, estimate: Callable[[Any], CampaignEstimate], observe: Any = None,
            on_caller: bool = False) -> None:
        self.add_pair(provider, CampaignProviderAdapter(provider, estimate=estimate, observe=observe, on_caller=on_caller))

    def add_pair(self, provider: Any, campaign: Any) -> None:
        self.observations.append(provider)
        self.campaign.append(campaign)

    def add_planned(self, provider: Any, *, on_caller: bool = False) -> None:
        """A check that plans its own Doctor run."""
        self.add(provider, estimate=provider.campaign_estimate, observe=provider.observe_campaign, on_caller=on_caller)

    def add_over(self, provider: Any, schema: str, *paths: Path, observe: Any = None, **options: bool) -> None:
        """A check that judges these files as they are when Doctor plans it."""
        self.add(provider, estimate=lambda _health: _path_estimate(schema, paths, **options), observe=observe)

    def leave_out(self, reason: str, *provider_ids: str) -> None:
        self.unavailable.update(dict.fromkeys(provider_ids, reason))


def _add_installation(checks: _Checks) -> None:
    from daecore.daemon.assurance_provider.installation import (
        HomeFolderProvider,
        RuntimeConfigurationProvider,
    )
    from daecore.daemon.assurance_provider.settings_file import SettingsFileProvider
    from daecore.relay_support.home_location import home_pointer_path

    home = checks.home
    checks.add_over(RuntimeConfigurationProvider(home), "daecore.runtime-assurance-subject.v2",
                    home / "runtime" / "current", hash_small_files=True)
    checks.add_over(SettingsFileProvider(home), "daecore.settings-assurance-subject.v1",
                    home / "daecore.toml", hash_small_files=True)
    checks.add_over(HomeFolderProvider(home), "daecore.folder-assurance-subject.v1",
                    home_pointer_path(), hash_small_files=True)


def _reserve_unknown(_status: Any) -> bool:
    raise ObservationUnavailable(
        'model_probe_unavailable',
        details=('the settings could not be read, so the GPU reserve is unknown',),
    )


def _add_models(checks: _Checks, config: Any) -> None:
    from daecore.inference.assurance_provider import AccelerationProvider, ModelInferenceProvider

    # The model checks load models in probe processes that only Doctor's own thread can stop
    # on Ctrl-C, so they run there, one at a time.
    if config is None:
        checks.leave_out('configuration_authority_unreadable', ModelInferenceProvider.provider_id)
        # Without settings the operator's GPU reserve is unknown: discovery still
        # reports, but the execution probe would admit against a zero reserve.
        checks.add_planned(AccelerationProvider(runtime_verifier=_reserve_unknown), on_caller=True)
        return
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
    checks.add_planned(ModelInferenceProvider(config), on_caller=True)
    checks.add_planned(AccelerationProvider(), on_caller=True)


def _storage_paths(home: Path) -> tuple[Path, ...]:
    from daecore.paths import memory_store_dirs

    paths: list[Path] = []
    for directory in memory_store_dirs(home):
        store = directory / "store.enc"
        paths.extend((store, store.with_name(store.name + "-wal")))
    return tuple(paths)


def _add_storage(checks: _Checks, config: Any, master_supplier: Callable[[], Any]) -> None:
    from daecore.storage.assurance_provider import (
        StorageEncryptionProvider,
        StorageIntegrityProvider,
    )

    home = checks.home
    checks.add_over(StorageEncryptionProvider(home, master_supplier=master_supplier),
                    "daecore.encryption-assurance-subject.v2", home / "meta.enc", home / "meta.enc-wal",
                    normalize_empty_sqlite_wals=True)
    storage = StorageIntegrityProvider(home, config=config)
    # The stores are listed when Doctor plans the check, not now.
    checks.add(storage, estimate=lambda _health: _path_estimate(
        "daecore.storage-assurance-subject.v4", _storage_paths(home), normalize_empty_sqlite_wals=True),
        observe=storage.observe_campaign)


def _add_memory(checks: _Checks, master_key: bytes | None, without_key: str) -> None:
    from daecore.memory.assurance_provider import (
        CodeReferenceChecksProvider,
        MemoryLifecycleProvider,
        MemoryReading,
        MemorySearchUpdatesProvider,
        MemoryWordIndexProvider,
    )

    # The code reference checks read the daemon's log and the registry, never the store, so need no key.
    # Only the registry is pinned: the running daemon writes to its log all the time, and these checks
    # judge its recent history, so a line written while Doctor runs must not void every check.
    checks.add_over(CodeReferenceChecksProvider(checks.home), "daecore.code-reference-checks-subject.v1",
                    checks.home / "workspaces.toml")
    store_checks = (MemoryLifecycleProvider, MemoryWordIndexProvider, MemorySearchUpdatesProvider)
    if master_key is None:
        checks.leave_out(without_key, *(check.provider_id for check in store_checks))
        return
    # One inspection of the memory store serves the three checks that judge its parts.
    memory = MemoryReading(checks.home, master_key)
    for check in store_checks:
        checks.add_planned(check(memory))


def _add_index(checks: _Checks, config: Any, master_key: bytes | None, *, workspace_count: int | None,
               without_key: str) -> None:
    from daecore.retrieval.assurance_provider.index_check import RetrievalProvider
    from daecore.retrieval.assurance_provider.workspace_checks import (
        FILE_CHECK,
        FOLDER_CHECK,
        WorkspaceLedgerProvider,
    )

    if master_key is None or config is None:
        checks.leave_out(without_key if master_key is None else 'configuration_authority_unreadable',
                         RetrievalProvider.provider_id, f'{FILE_CHECK}.provider', f'{FOLDER_CHECK}.provider')
        return
    checks.add_planned(RetrievalProvider(config, master_key, workspace_count=workspace_count))
    for stem in (FILE_CHECK, FOLDER_CHECK):
        check = WorkspaceLedgerProvider(stem, config, master_key)
        checks.add(check, estimate=check.campaign_estimate)


def _private_files(home: Path, config: Any):
    """Doctor's own judgment of who can open Daecore's private files, as the service makes it."""
    from daecore.security.posture import judge_home_posture
    from daecore.setup.assurance_provider import managed_sandbox_grants

    return judge_home_posture(home, config=config, host_sandboxes=managed_sandbox_grants())


def _add_service(checks: _Checks, config: Any) -> None:
    from daecore.daemon.assurance_provider.connections import McpContinuityProvider
    from daecore.daemon.assurance_provider.saved_state import BackgroundTasksProvider
    from daecore.daemon.assurance_provider.service_checks import (
        BackgroundServicesProvider,
        FolderPrivacyProvider,
        LiveUpdatesProvider,
        MemoryImportsProvider,
        RunningModelsProvider,
        SearchTimeoutsProvider,
    )
    from daecore.daemon.assurance_provider.service_reading import ServiceReading

    home = checks.home
    # One reading of the running service serves every check that judges a part of it.
    service = ServiceReading(home)
    service_files = (home / "daemon.pid", home / "runtime" / "current")
    for provider, schema, *extra in (
        (BackgroundServicesProvider(home, reading=service), "daecore.service-assurance-subject.v2"),
        (RunningModelsProvider(home, reading=service), "daecore.running-models-assurance-subject.v1"),
        (FolderPrivacyProvider(home, reading=service, inspect=lambda: _private_files(home, config)),
         "daecore.privacy-assurance-subject.v1", home / "daecore.toml"),
        (LiveUpdatesProvider(home, reading=service), "daecore.live-updates-assurance-subject.v1",
         home / "watcher-state.json"),
        (MemoryImportsProvider(home, reading=service), "daecore.memory-imports-assurance-subject.v1"),
        (SearchTimeoutsProvider(home, reading=service), "daecore.search-timeouts-assurance-subject.v1"),
    ):
        checks.add_over(provider, schema, *service_files, *extra, observe=provider.observe_campaign, hash_small_files=True)
    tasks = BackgroundTasksProvider(home)
    checks.add_over(tasks, "daecore.tasks-assurance-subject.v1", home / "scheduler_state.json",
                    observe=tasks.observe_campaign, hash_small_files=True)
    # The rotated logs are listed when Doctor plans the check, not now.
    checks.add(McpContinuityProvider(home), estimate=lambda _health: _path_estimate(
        "daecore.transport-assurance-subject.v1", tuple(sorted(file_probe.path_glob(home, "mcp_events.jsonl*")))))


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


def _add_records(checks: _Checks, ledger: Any, catalog: Any, integrity_owner: Any, without_ledger: str) -> None:
    from daecore.assurance.control_provider import MonitoringRepairProvider
    from daecore.observability.assurance_provider import (
        EventSchemaCampaignProvider,
        EventSchemaProvider,
    )

    if ledger is None or integrity_owner is None:
        checks.leave_out(without_ledger, MonitoringRepairProvider.provider_id)
    else:
        checks.add(MonitoringRepairProvider(integrity_owner),
                   estimate=lambda _health: _ledger_estimate(ledger, catalog.digest), on_caller=True)
    events = EventSchemaProvider(checks.home)
    checks.add_pair(events, EventSchemaCampaignProvider(events, checks.home))


def _add_agent_apps(checks: _Checks) -> None:
    from daecore.setup.assurance_provider import HostIntegrationsProvider, ModelReportingProvider

    host = HostIntegrationsProvider()
    checks.add(host, estimate=host.campaign_estimate)
    # The recent writes move with every call, so the check pins no files and a
    # new write leaves the identity Doctor pins for it unchanged.
    checks.add_over(ModelReportingProvider(), "daecore.model-reporting-assurance-subject.v1")


def _add_recovery(checks: _Checks, ledger: Any, engine: Any, master_key: bytes | None, *,
                  scratch_root: Path | str | None, without_ledger: str) -> None:
    from daecore.backup.checkpoint.provider import (
        RecoveryCheckpointProvider,
        RecoverySemanticProvider,
    )

    if ledger is None or engine is None or master_key is None:
        checks.leave_out(without_ledger, RecoveryCheckpointProvider.provider_id)
        return
    checks.add_pair(RecoveryCheckpointProvider(ledger, engine),
                    RecoverySemanticProvider(ledger, engine, master_key=master_key, scratch_root=scratch_root))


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
    checks = _Checks(Path(home))
    master_key = bytes(master.key) if master is not None else None
    _add_installation(checks)
    _add_models(checks, config)
    _add_storage(checks, config, master_supplier or (lambda: master))
    _add_memory(checks, master_key, authority_unavailable)
    _add_index(checks, config, master_key, workspace_count=workspace_count, without_key=authority_unavailable)
    _add_service(checks, config)
    _add_records(checks, ledger, catalog, integrity_owner, authority_unavailable)
    _add_agent_apps(checks)
    _add_recovery(checks, ledger, checkpoint_engine, master_key, scratch_root=scratch_root,
                  without_ledger=authority_unavailable)

    observations, campaign = ProviderRegistry(checks.observations), ProviderRegistry(checks.campaign)
    expected = set(catalog.provider_ids)
    if any(set(registry.ids()) | set(checks.unavailable) != expected for registry in (observations, campaign)):
        raise RuntimeError("production assurance providers differ from the compiled catalog")
    return AssuranceProviderSet(observations, campaign, integrity_owner, checks.unavailable)


__all__ = [
    "AssuranceProviderSet",
    "AssuranceRuntimeContext",
    "build_assurance_provider_set",
    "load_assurance_runtime_context",
]
