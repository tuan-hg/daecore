"""One production provider set shared by Doctor, Deep, and monitoring."""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.assurance.deep import (
    DeepEstimate,
    DeepProviderAdapter,
    digest_identity,
    path_identity,
    sqlite_wal_identity,
)
from daecore.assurance.providers import ProviderRegistry


@dataclass(frozen=True, slots=True)
class AssuranceProviderSet:
    observations: ProviderRegistry
    deep: ProviderRegistry


@dataclass(frozen=True, slots=True)
class AssuranceRuntimeContext:
    config: Any | None
    workspace_count: int


def load_assurance_runtime_context(
    config_override: Any | None = None,
) -> AssuranceRuntimeContext:
    """Resolve non-mutating provider inputs once for every assurance consumer."""
    config = config_override
    if config is None:
        try:
            from daecore.config.loader import load_config

            config = load_config()
        except (OSError, RuntimeError, TypeError, ValueError):
            config = None
    try:
        from daecore.workspace.registry import load_registry

        workspaces = load_registry().enabled_workspaces()
    except (OSError, TypeError, ValueError):
        return AssuranceRuntimeContext(config, 0)
    return AssuranceRuntimeContext(config, len(workspaces))


def _path_estimate(
    schema: str,
    paths: tuple[Path, ...],
    *,
    hash_small_files: bool = False,
    normalize_empty_sqlite_wals: bool = False,
) -> DeepEstimate:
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
    return DeepEstimate(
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


def _storage_assurance_paths(home: Path, config: Any) -> tuple[Path, ...]:
    from daecore.storage.integrity import plaintext_residue_paths

    return tuple(
        dict.fromkeys(
            (
                *_storage_paths(home),
                *plaintext_residue_paths(home, config),
            )
        )
    )


def _ledger_estimate(ledger: Any, catalog_digest: str) -> DeepEstimate:
    head = ledger.verify_integrity()
    projection = ledger.verify_projection_consistency()
    return DeepEstimate(
        identity_digest=digest_identity(
            {
                "schema": "daecore.assurance-controller-subject.v1",
                "catalog_digest": catalog_digest,
                "ledger_sequence": head.sequence,
                "ledger_hash": head.event_hash,
                "projection_digest": projection,
            }
        ),
        work_units=max(1, head.sequence),
        work_unit="events",
    )


def build_assurance_provider_set(
    *,
    home: Path | str,
    config: Any,
    key_verdict: Any,
    ledger: Any,
    catalog: Any,
    repair_registry: Any,
    checkpoint_engine: Any,
    workspace_count: int,
    scratch_root: Path | str | None = None,
    key_verdict_supplier: Callable[[], Any] | None = None,
) -> AssuranceProviderSet:
    """Construct exact registries and refuse catalog/provider drift."""
    from daecore.assurance.control_provider import MonitoringRepairProvider
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.backup.checkpoint.provider import (
        RecoveryCheckpointProvider,
        RecoverySemanticProvider,
    )
    from daecore.config.assurance_provider import RuntimeConfigurationProvider
    from daecore.daemon.assurance_provider import (
        BackgroundServicesProvider,
        McpContinuityProvider,
    )
    from daecore.inference.assurance_provider import (
        AccelerationProvider,
        ModelInferenceProvider,
    )
    from daecore.memory.assurance_provider import MemoryLifecycleProvider
    from daecore.observability.assurance_provider import (
        EventSchemaDeepProvider,
        EventSchemaProvider,
    )
    from daecore.retrieval.assurance_provider import RetrievalProvider
    from daecore.setup.assurance_provider import HostIntegrationsProvider
    from daecore.storage.assurance_provider import (
        StorageEncryptionProvider,
        StorageIntegrityProvider,
    )

    resolved_home = Path(home)
    master_key = bytes(key_verdict.key)
    breach_watcher = BreachWatcher(resolved_home)
    providers = (
        RuntimeConfigurationProvider(resolved_home),
        ModelInferenceProvider(config),
        AccelerationProvider(),
        StorageEncryptionProvider(
            resolved_home,
            key_verdict_supplier=(
                key_verdict_supplier
                if key_verdict_supplier is not None
                else lambda: key_verdict
            ),
        ),
        StorageIntegrityProvider(
            resolved_home,
            config=config,
            breach_watcher=breach_watcher,
        ),
        MemoryLifecycleProvider(resolved_home, master_key),
        RetrievalProvider(
            config,
            master_key,
            workspace_count=workspace_count,
        ),
        BackgroundServicesProvider(resolved_home),
        McpContinuityProvider(resolved_home),
        MonitoringRepairProvider(
            ledger,
            breach_watcher=breach_watcher,
            repair_ready=lambda: (
                set(repair_registry.ids()) == set(catalog.recipe_ids)
            ),
        ),
        EventSchemaProvider(resolved_home),
        HostIntegrationsProvider(),
        RecoveryCheckpointProvider(ledger),
    )
    observations = ProviderRegistry(providers)
    expected = set(catalog.provider_ids)
    if set(observations.ids()) != expected:
        raise RuntimeError(
            "production assurance providers differ from the compiled catalog"
        )

    by_id = {provider.provider_id: provider for provider in providers}
    adapters = (
        DeepProviderAdapter(
            by_id["runtime.configuration.provider"],
            estimate=lambda _health: _path_estimate(
                "daecore.runtime-assurance-subject.v1",
                (
                    resolved_home / "daecore.toml",
                    resolved_home / "runtime" / "current",
                ),
                hash_small_files=True,
            ),
            action="Checking runtime configuration . . .",
        ),
        DeepProviderAdapter(
            by_id["models.inference.provider"],
            estimate=by_id["models.inference.provider"].deep_estimate,
            action="Checking model artifacts . . .",
            observe=by_id["models.inference.provider"].observe_deep,
        ),
        DeepProviderAdapter(
            by_id["models.acceleration.provider"],
            estimate=by_id["models.acceleration.provider"].deep_estimate,
            action="Checking acceleration providers . . .",
            observe=by_id["models.acceleration.provider"].observe_deep,
        ),
        DeepProviderAdapter(
            by_id["storage.encryption.provider"],
            estimate=lambda _health: _path_estimate(
                "daecore.encryption-assurance-subject.v1",
                (
                    resolved_home / "meta.enc",
                    resolved_home / "meta.enc-wal",
                ),
            ),
            action="Checking encryption authority . . .",
        ),
        DeepProviderAdapter(
            by_id["storage.integrity-signals.provider"],
            estimate=lambda _health: _path_estimate(
                "daecore.storage-assurance-subject.v2",
                _storage_assurance_paths(resolved_home, config),
                normalize_empty_sqlite_wals=True,
            ),
            action="Checking encrypted stores . . .",
            observe=by_id["storage.integrity-signals.provider"].observe_deep,
        ),
        DeepProviderAdapter(
            by_id["memory.lifecycle.provider"],
            estimate=by_id["memory.lifecycle.provider"].deep_estimate,
            action="Checking memory lifecycle . . .",
            observe=by_id["memory.lifecycle.provider"].observe_deep,
        ),
        DeepProviderAdapter(
            by_id["index.retrieval.provider"],
            estimate=by_id["index.retrieval.provider"].deep_estimate,
            action="Checking retrieval generation . . .",
            observe=by_id["index.retrieval.provider"].observe_deep,
        ),
        DeepProviderAdapter(
            by_id["background.services.provider"],
            estimate=lambda _health: _path_estimate(
                "daecore.service-assurance-subject.v1",
                (
                    resolved_home / "daemon.pid",
                    resolved_home / "runtime" / "current",
                ),
                hash_small_files=True,
            ),
            action="Checking background services . . .",
            observe=by_id["background.services.provider"].observe_deep,
        ),
        DeepProviderAdapter(
            by_id["background.mcp-continuity.provider"],
            estimate=lambda _health: _path_estimate(
                "daecore.transport-assurance-subject.v1",
                tuple(sorted(resolved_home.glob("mcp_events.jsonl*"))),
            ),
            action="Checking transport continuity . . .",
        ),
        DeepProviderAdapter(
            by_id["monitoring.repair.provider"],
            estimate=lambda _health: _ledger_estimate(ledger, catalog.digest),
            action="Checking assurance integrity . . .",
        ),
        EventSchemaDeepProvider(
            by_id["observability.event-schema.provider"],
            resolved_home,
        ),
        DeepProviderAdapter(
            by_id["host.integrations.provider"],
            estimate=by_id["host.integrations.provider"].deep_estimate,
            action="Checking host integrations . . .",
        ),
        RecoverySemanticProvider(
            ledger,
            checkpoint_engine,
            master_key=master_key,
            scratch_root=scratch_root,
        ),
    )
    deep = ProviderRegistry(adapters)
    if set(deep.ids()) != expected:
        raise RuntimeError("Deep assurance providers differ from the compiled catalog")
    return AssuranceProviderSet(observations=observations, deep=deep)


__all__ = [
    "AssuranceProviderSet",
    "AssuranceRuntimeContext",
    "build_assurance_provider_set",
    "load_assurance_runtime_context",
]
