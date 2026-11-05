"""Feature-owned assurance providers for inference and acceleration."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.assurance.campaign import CampaignEstimate, digest_identity, path_identity
from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import (
    ObservationUnavailable,
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.inference import placement
from daecore.inference.execution import AcceleratorError
from daecore.time_utils import utc_now


@dataclass(frozen=True, slots=True)
class ModelInventory:
    configured_models: int
    required_models: int
    required_ready_models: int
    ready_models: int
    artifact_ready_models: int
    classifier_ready: bool
    valid_policy: bool
    identity_digest: str
    work_bytes: int
    reranker_applicable: bool = True
    classifier_installed: bool = False


@dataclass(frozen=True, slots=True)
class ModelExecutionReport:
    probed_models: int
    failed_models: int
    failures: tuple[str, ...] = ()


def _embedder_anchor(model_id: str) -> Path | None:
    from daecore.inference.model.registry import staged_embed_onnx_path

    return staged_embed_onnx_path(model_id)


def _resolve_onnx_graph(anchor: Path | None) -> Path | None:
    if anchor is None:
        return None
    path = Path(anchor)
    if file_probe.path_is_file(path):
        return path if path.suffix.casefold() == ".onnx" else None
    if not file_probe.path_is_dir(path):
        return None
    candidates = sorted(
        file_probe.path_rglob(path, "*.onnx"),
        key=lambda value: (
            value.name.casefold() not in {"model.onnx", "model_optimized.onnx"},
            "onnx" not in {part.casefold() for part in value.parts},
            len(value.parts),
            str(value).casefold(),
        ),
    )
    return candidates[0] if candidates else None


def _reranker_anchor(config: Any, record: Any | None = None) -> Path | None:
    """The graph selected by the shared status authority for this provider.

    A shared bundle can contain multiple graphs. Probing a preferred filename
    would test a different provider's calculations instead of the serving path.
    """
    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS

    if record is None:
        from daecore.inference.model_status import reranker_status

        record = reranker_status(config)
    spec = RERANK_BUNDLE_SPECS.get(str(config.reranker_model))
    if record.location is not None and spec is not None:
        for realization in spec.realizations:
            if realization.realization == record.realization:
                return Path(record.location) / realization.local_onnx_file
    return None


def _model_graphs(
    config: Any, inventory: ModelInventory,
) -> tuple[tuple[str, Path | None, tuple[str, ...]], ...]:
    """(role, graph path, provider chain) for every locally probeable role.

    Chains follow the active execution profile's per-role placements — the
    Doctor proof must execute the route serving actually uses, not a CPU
    stand-in — filtered by each artifact's own registered exclusions.
    """
    from daecore.inference.model.registry import filter_embed_providers
    from daecore.inference.providers import (
        bulk_classifier_providers,
        embedder_providers,
        query_path_providers,
        rerank_providers,
    )
    from daecore.inference.roles.classifier_artifacts import (
        filter_classifier_providers,
        resolve_model_dir,
    )

    embedder = str(config.embedder_model)
    embedder_graph = _resolve_onnx_graph(_embedder_anchor(embedder))
    classifier_graph = _resolve_onnx_graph(resolve_model_dir()) if inventory.classifier_installed else None
    reranker_anchor = _reranker_anchor(config)
    graphs: list[tuple[str, Path | None, tuple[str, ...]]] = []

    def add(role: str, path: Path | None, providers) -> None:
        chain = tuple(providers)
        if not any(existing[1:] == (path, chain) for existing in graphs):
            graphs.append((role, path, chain))

    add(
        "corpus-embedder",
        embedder_graph,
        filter_embed_providers(embedder, embedder_providers()),
    )
    add(
        "query-embedder",
        embedder_graph,
        filter_embed_providers(embedder, query_path_providers()),
    )
    if inventory.reranker_applicable:
        add(
            "reranker",
            _resolve_onnx_graph(reranker_anchor),
            tuple(rerank_providers()) or ("CPUExecutionProvider",),
        )
    if inventory.classifier_ready:
        add(
            "bulk-classifier",
            classifier_graph,
            filter_classifier_providers(bulk_classifier_providers()),
        )
    return tuple(graphs)


def inspect_model_execution(config: Any, inventory: ModelInventory) -> ModelExecutionReport:
    """Run every locally ready configured graph without downloading artifacts.

    ``failures`` names each failing role with the probe's reason, so a
    placement fault reads as one and not as a graph that would not run.
    """
    graphs = _model_graphs(config, inventory)
    failures: list[str] = []
    unavailable: list[str] = []
    for role, path, providers in graphs:
        try:
            reason = (
                'no local graph' if path is None
                else placement.placement_failure(path, providers)
            )
        except AcceleratorError as exc:
            if exc.temporary:
                unavailable.append(f'{role}: {exc.user_message}')
                continue
            reason = exc.user_message
        if reason is not None:
            failures.append(f'{role}: {reason}')
    if unavailable:
        raise ObservationUnavailable('model_probe_unavailable',
                                     details=tuple(line[:512] for line in (*unavailable, *failures)[:20]))
    return ModelExecutionReport(
        probed_models=len(graphs),
        failed_models=len(failures),
        failures=tuple(failures),
    )


def _active_runtime_python() -> str | None:
    """Probe the same serving runtime as relay and CLI spawn, or refuse."""
    import os

    from daecore.paths import home
    from daecore.relay_support.runtime_selection import select_runtime

    target = select_runtime(home()).require_target()
    return str(target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")) if target else None


def verify_active_runtime_route(status: Any) -> bool:
    """Execute the provider route of the active execution profile.

    The probed mode comes only from a healthy persisted profile record. A raw
    provider list cannot invent operating authority for an unconfigured or
    corrupt installation. The probe targets the active managed runtime's
    interpreter when the pointer resolves.
    """
    from daecore.inference.accelerator import (
        runtime_install_plan,
        verify_runtime_provider,
    )
    from daecore.inference.profile import active_profile
    from daecore.relay_support.runtime_selection import DaemonRuntimeError

    active = active_profile()
    if active.provenance != "record":
        return False
    mode = active.profile.mode
    try:
        python = _active_runtime_python()
    except DaemonRuntimeError:
        return False
    try:
        verified, detail = verify_runtime_provider(
            runtime_install_plan(mode),
            python_executable=python,
        )
    except AcceleratorError as exc:
        if exc.temporary:
            raise ObservationUnavailable('model_probe_unavailable', details=(exc.user_message,)) from exc
        return False
    if verified is None:
        # A probe that ran out of time proves neither a working nor a broken route.
        raise ObservationUnavailable('model_probe_unavailable', details=(detail,))
    return verified


def inspect_model_inventory(config: Any) -> ModelInventory:
    """Inspect configured local model identities without staging or inference.

    Per-role readiness and locations come from the shared status authority
    (`inference.model_status`) — the same records Doctor's model checks
    report — so the assurance ledger and the diagnosis surface can never
    disagree about what counts as ready."""
    from daecore.inference.model.registry import embed_model_fingerprint
    from daecore.inference.model_status import (
        classifier_status,
        embedder_status,
        reranker_status,
    )
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE, resolve_model_dir
    from daecore.storage.index import model_policy

    embedder = str(config.embedder_model)
    reranker = str(config.reranker_model)
    valid_policy = (
        model_policy.model_is_allowed(embedder, model_policy.ALLOWED_EMBEDDER_MODELS)
        and model_policy.model_is_allowed(reranker, model_policy.ALLOWED_RERANKER_MODELS)
    )
    embedder_record = embedder_status(config)
    reranker_record = reranker_status(config)
    from daecore.classifier.installation import installed

    classifier_installed = installed()
    classifier_record = classifier_status() if classifier_installed else None
    embedder_ready = valid_policy and embedder_record.ready
    reranker_applicable = reranker_record.applicable
    reranker_ready = valid_policy and reranker_applicable and reranker_record.ready
    classifier_ready = classifier_record is not None and classifier_record.ready

    classifier_dir = resolve_model_dir() if classifier_installed else None
    embedder_anchor = _embedder_anchor(embedder)
    reranker_anchor = _reranker_anchor(config, reranker_record)
    anchor_identities = {
        "embedder": (
            path_identity(embedder_anchor)
            if embedder_anchor is not None
            else {"state": "absent"}
        ),
        "reranker": (
            path_identity(reranker_anchor)
            if reranker_anchor is not None
            else {"state": "absent"}
        ),
        "classifier": (
            path_identity(classifier_dir)
            if classifier_dir is not None
            else {"state": "absent"}
        ),
    }
    work_bytes = sum(
        int(identity.get("size", 0))
        for identity in anchor_identities.values()
        if identity.get("state") == "file"
    )
    material = {
        "schema": "daecore.model-assurance.v1",
        "embedder": {
            "id": embedder,
            "semantic_identity": embed_model_fingerprint(embedder),
            "ready": embedder_ready,
            "anchor": anchor_identities["embedder"],
        },
        "reranker": {
            "id": reranker,
            "applicable": reranker_applicable,
            "ready": reranker_ready,
            "anchor": anchor_identities["reranker"],
        },
        "classifier": {
            "bundle_id": CLASSIFIER_BUNDLE.bundle_id,
            "revision": CLASSIFIER_BUNDLE.revision,
            "ready": classifier_ready,
            "anchor": anchor_identities["classifier"],
        },
        "valid_policy": valid_policy,
        "classifier_installed": classifier_installed,
    }
    required = 1 + int(reranker_applicable)
    ready = int(embedder_ready) + int(reranker_ready)
    return ModelInventory(
        configured_models=2 + int(classifier_installed),
        required_models=required,
        required_ready_models=ready,
        ready_models=ready + int(classifier_ready),
        artifact_ready_models=ready + int(classifier_ready),
        classifier_ready=classifier_ready,
        classifier_installed=classifier_installed,
        reranker_applicable=reranker_applicable,
        valid_policy=valid_policy,
        identity_digest=digest_identity(material),
        work_bytes=max(1, work_bytes),
    )


class ModelInferenceProvider:
    provider_id = "models.inference.provider"
    provider_version = "1"

    def __init__(
        self,
        config: Any,
        *,
        inventory_supplier: Callable[[], ModelInventory] | None = None,
        execution_supplier: Callable[[ModelInventory], ModelExecutionReport] | None = None,
        clock=utc_now,
    ) -> None:
        self._config = config
        self._inventory_supplier = inventory_supplier or (
            lambda: inspect_model_inventory(config)
        )
        self._execution_supplier = execution_supplier or (
            lambda inventory: inspect_model_execution(self._config, inventory)
        )
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_health(health)
        inventory = self._inventory_supplier()
        return self._result_for(inventory)

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        self._require_health(health)
        inventory = self._inventory_supplier()
        base = self._result_for(inventory)
        if base.verdict is ObservationVerdict.FAIL:
            return base
        execution = self._execution_supplier(inventory)
        counts = {
            "artifact_ready_models": inventory.artifact_ready_models,
            "configured_models": inventory.configured_models,
            "failed_model_probes": execution.failed_models,
            "probed_models": execution.probed_models,
            "required_ready_models": inventory.required_ready_models,
            "reranker_applicable": int(inventory.reranker_applicable),
            "ready_models": inventory.ready_models,
        }
        if execution.failed_models:
            from dataclasses import replace

            return replace(self._result(
                ObservationVerdict.FAIL,
                "model_functional_probe_failed",
                counts,
            ), details=tuple(line[:512] for line in execution.failures[:20]))
        if inventory.classifier_installed and not inventory.classifier_ready:
            return self._result(
                ObservationVerdict.WARN,
                "classifier_model_unavailable",
                counts,
            )
        if not inventory.reranker_applicable:
            return self._result(
                ObservationVerdict.WARN,
                "reranker_provider_unavailable",
                counts,
            )
        return self._result(
            ObservationVerdict.PASS,
            "model_inference_verified",
            counts,
        )

    def _result_for(self, inventory: ModelInventory) -> ProviderResult:
        counts = {
            "artifact_ready_models": inventory.artifact_ready_models,
            "configured_models": inventory.configured_models,
            "required_ready_models": inventory.required_ready_models,
            "reranker_applicable": int(inventory.reranker_applicable),
            "ready_models": inventory.ready_models,
        }
        if not inventory.valid_policy:
            return self._result(ObservationVerdict.FAIL, "model_policy_invalid", counts)
        if inventory.required_ready_models < inventory.required_models:
            return self._result(ObservationVerdict.FAIL, "required_model_missing", counts)
        if inventory.classifier_installed and not inventory.classifier_ready:
            return self._result(ObservationVerdict.WARN, "classifier_model_unavailable", counts)
        if not inventory.reranker_applicable:
            return self._result(
                ObservationVerdict.WARN,
                "reranker_provider_unavailable",
                counts,
            )
        return self._result(ObservationVerdict.PASS, "model_inventory_verified", counts)

    def campaign_estimate(self, health: HealthContract) -> CampaignEstimate:
        self._require_health(health)
        inventory = self._inventory_supplier()
        graph_identities = {
            role: path_identity(path) if path is not None else {"state": "absent"}
            for role, path, _providers in _model_graphs(self._config, inventory)
        }
        work = sum(
            int(identity.get("size", 0))
            for identity in graph_identities.values()
            if identity.get("state") == "file"
        )
        return CampaignEstimate(
            identity_digest=digest_identity(
                {
                    "inventory": inventory.identity_digest,
                    "graphs": graph_identities,
                }
            ),
            work_units=max(1, work or inventory.work_bytes),
            work_unit="bytes",
        )

    def _require_health(self, health: HealthContract) -> None:
        if health.provider_id != self.provider_id:
            raise ValueError("model provider received the wrong health contract")

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: dict[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
        )


class AccelerationProvider:
    provider_id = "models.acceleration.provider"
    provider_version = "1"

    def __init__(
        self,
        *,
        status_supplier: Callable[[], Any] | None = None,
        runtime_verifier: Callable[[Any], bool] = verify_active_runtime_route,
        clock=utc_now,
    ) -> None:
        if status_supplier is None:
            from daecore.inference.accelerator import detect_accelerator_status

            status_supplier = detect_accelerator_status
        self._status_supplier = status_supplier
        self._runtime_verifier = runtime_verifier
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_health(health)
        return self._result_for(self._status_supplier())

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        self._require_health(health)
        status = self._status_supplier()
        base = self._result_for(status)
        if base.verdict is ObservationVerdict.FAIL:
            return base
        counts = dict(base.counts)
        verified = self._runtime_verifier(status)
        counts["runtime_route_probes"] = 1
        counts["runtime_route_failures"] = int(not verified)
        if not verified:
            return self._result(
                ObservationVerdict.FAIL,
                "runtime_provider_execution_failed",
                counts,
            )
        return self._result(base.verdict, base.reason_code, counts)

    def _result_for(self, status: Any) -> ProviderResult:
        from daecore.inference.accelerator import accelerated_provider_names, discovery_unproven
        from daecore.inference.profile import active_profile, effective_suspect

        if discovery_unproven(status):
            # A discovery that ran out of time proves neither a working nor a missing runtime.
            raise ObservationUnavailable('model_probe_unavailable', details=(status.import_error,))

        providers = tuple(str(value) for value in status.providers)
        # Whitelisted local-compute providers only: ONNX Runtime ships
        # non-compute stubs (AzureExecutionProvider) in the default list, and
        # counting them as acceleration both fakes a GPU pass and suppresses
        # the acceleration_not_active finding that drives the promote repair.
        accelerated = len(accelerated_provider_names(providers))
        active = active_profile()
        record = active.record
        suspect = effective_suspect(active)
        counts = {
            "available_providers": len(providers),
            "accelerated_providers": accelerated,
            "gpu_hardware": int(bool(status.gpu_hardware_detected)),
            "profile_recorded": int(active.provenance == "record"),
            "profile_pending": int(bool(record and record.pending)),
            "profile_unfinished": int(
                bool(record and record.acceleration_unfinished)
            ),
            "profile_suspect": len(suspect) if suspect else 0,
        }
        if status.import_error:
            return self._result(ObservationVerdict.FAIL, "runtime_provider_unavailable", counts)
        if status.shadowed_provider_package:
            return self._result(ObservationVerdict.FAIL, "runtime_provider_shadowed", counts)
        if "DmlExecutionProvider" in providers:
            return self._result(ObservationVerdict.FAIL, "runtime_provider_unsupported", counts)
        if (
            not status.gpu_hardware_detected
            and active.profile.mode == "cpu"
            and not (record and record.pending)
            and not (record and record.acceleration_unfinished)
        ):
            return self._result(
                ObservationVerdict.NOT_APPLICABLE,
                "acceleration_hardware_unavailable",
                counts,
            )
        if active.provenance != "record":
            return self._result(ObservationVerdict.WARN, "profile_state_invalid", counts)
        if record is not None and record.pending is not None:
            return self._result(ObservationVerdict.WARN, "profile_rebuild_pending", counts)
        if record is not None and record.acceleration_unfinished is not None:
            return self._result(
                ObservationVerdict.WARN, "profile_activation_unfinished", counts,
            )
        if suspect is not None:
            return self._result(ObservationVerdict.WARN, "profile_suspect_degraded", counts)
        if (
            record is not None
            and record.requested_source == "explicit"
            and record.requested_mode == "cpu"
        ):
            return self._result(
                ObservationVerdict.NOT_APPLICABLE,
                "acceleration_declined",
                counts,
            )
        from daecore.runtime_contracts import runtime_install_plan

        required = (runtime_install_plan(active.profile.mode).provider
                    if active.profile.mode != 'cpu' else None)
        if required is not None:
            if required in providers and accelerated:
                return self._result(
                    ObservationVerdict.PASS, "acceleration_verified", counts,
                )
            return self._result(
                ObservationVerdict.WARN,
                "acceleration_not_active",
                counts,
            )
        if not status.gpu_hardware_detected:
            return self._result(
                ObservationVerdict.NOT_APPLICABLE,
                "acceleration_hardware_unavailable",
                counts,
            )
        return self._result(ObservationVerdict.WARN, "acceleration_not_active", counts)

    def campaign_estimate(self, health: HealthContract) -> CampaignEstimate:
        self._require_health(health)
        status = self._status_supplier()
        from daecore.inference.profile import active_profile

        active = active_profile()
        material = {
            "schema": "daecore.acceleration-assurance.v1",
            "providers": sorted(str(value) for value in status.providers),
            "hardware": bool(status.gpu_hardware_detected),
            "platform": str(status.platform),
            "import_error": bool(status.import_error),
            "shadowed": bool(status.shadowed_provider_package),
            "profile": active.profile.profile_id,
            "profile_provenance": active.provenance,
        }
        return CampaignEstimate(
            identity_digest=digest_identity(material),
            work_units=max(1, len(tuple(status.providers))),
            work_unit="providers",
        )

    def _require_health(self, health: HealthContract) -> None:
        if health.provider_id != self.provider_id:
            raise ValueError("acceleration provider received the wrong health contract")

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: dict[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
        )


__all__ = [
    "AccelerationProvider",
    "ModelInferenceProvider",
    "ModelExecutionReport",
    "ModelInventory",
    "inspect_model_execution",
    "inspect_model_inventory",
    "verify_active_runtime_route",
]
