"""Feature-owned assurance providers for inference and acceleration."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.assurance.contracts import HealthContract
from daecore.assurance.deep import DeepEstimate, digest_identity, path_identity
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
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


@dataclass(frozen=True, slots=True)
class ModelExecutionReport:
    probed_models: int
    failed_models: int


def _existing_cache_anchor(model_id: str) -> Path | None:
    from daecore.inference.model.status import model_cache_candidates

    return next((path for path in model_cache_candidates(model_id) if path.exists()), None)


def _embedder_anchor(model_id: str) -> Path | None:
    from daecore.inference.model.registry import get_embed_spec, staged_embed_onnx_path

    staged = staged_embed_onnx_path(model_id)
    if staged is not None:
        return staged
    # The cache-presence heuristic serves unmanaged (fastembed-native) ids
    # only: a managed bundle that does not verify has no honest anchor, and a
    # bring-your-own id has no hub cache to guess at.
    if get_embed_spec(model_id) is not None or model_id.startswith("daecore/"):
        return None
    return _existing_cache_anchor(model_id)


def _resolve_onnx_graph(anchor: Path | None) -> Path | None:
    if anchor is None:
        return None
    path = Path(anchor)
    if path.is_file():
        return path if path.suffix.casefold() == ".onnx" else None
    if not path.is_dir():
        return None
    candidates = sorted(
        path.rglob("*.onnx"),
        key=lambda value: (
            value.name.casefold() not in {"model.onnx", "model_optimized.onnx"},
            "onnx" not in {part.casefold() for part in value.parts},
            len(value.parts),
            str(value).casefold(),
        ),
    )
    return candidates[0] if candidates else None


def _reranker_anchor(config: Any, record: Any | None = None) -> Path | None:
    """Where the configured reranker's bytes would live, if anywhere.

    The shared status authority resolves the location (managed realization
    directory or bring-your-own directory); fastembed-native ids fall back to
    the cache-candidate heuristic because they have no registered manifest.
    Callers that already resolved the role's status record pass it through
    instead of paying a second resolution."""
    if record is None:
        from daecore.inference.model.status import reranker_status

        record = reranker_status(config)
    if record.location is not None:
        return Path(record.location)
    if not str(config.reranker_model).startswith("daecore/"):
        return _existing_cache_anchor(str(config.reranker_model))
    return None


def _model_graphs(config: Any, inventory: ModelInventory) -> tuple[tuple[str, Path | None], ...]:
    from daecore.inference.classifier import _resolve_model_dir

    embedder = str(config.embedder_model)
    reranker_anchor = _reranker_anchor(config)
    graphs: list[tuple[str, Path | None]] = [(
        "embedder",
        _resolve_onnx_graph(_embedder_anchor(embedder)),
    )]
    if inventory.reranker_applicable:
        graphs.append(("reranker", _resolve_onnx_graph(reranker_anchor)))
    if inventory.classifier_ready:
        graphs.append(("classifier", _resolve_onnx_graph(_resolve_model_dir())))
    return tuple(graphs)


def _probe_onnx_graph(path: Path) -> bool:
    """Execute one graph with shape-compatible synthetic inputs, without staging."""
    try:
        import numpy as np
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"],
        )
        dtypes = {
            "tensor(bool)": np.bool_,
            "tensor(double)": np.float64,
            "tensor(float)": np.float32,
            "tensor(float16)": np.float16,
            "tensor(int32)": np.int32,
            "tensor(int64)": np.int64,
            "tensor(uint8)": np.uint8,
        }
        inputs = {}
        for item in session.get_inputs():
            dtype = next(
                (value for key, value in dtypes.items() if key in item.type),
                None,
            )
            if dtype is None:
                return False
            shape = tuple(
                int(dimension)
                if isinstance(dimension, int) and dimension > 0
                else (8 if index == 1 else 1)
                for index, dimension in enumerate(item.shape)
            )
            fill = 1 if "attention_mask" in item.name.casefold() else 0
            inputs[item.name] = np.full(shape, fill, dtype=dtype)
        outputs = session.run(None, inputs)
        return bool(outputs) and all(
            np.asarray(output).size > 0
            and np.isfinite(np.asarray(output, dtype=np.float64)).all()
            for output in outputs
        )
    except Exception:  # runtime/provider exceptions are the failed proof
        return False


def inspect_model_execution(config: Any, inventory: ModelInventory) -> ModelExecutionReport:
    """Run every locally ready configured graph without downloading artifacts."""
    graphs = _model_graphs(config, inventory)
    failures = sum(path is None or not _probe_onnx_graph(path) for _role, path in graphs)
    return ModelExecutionReport(probed_models=len(graphs), failed_models=failures)


def verify_active_runtime_route(status: Any) -> bool:
    """Execute the provider route selected by a fresh process."""
    from daecore.inference.accelerator import (
        runtime_install_plan,
        verify_runtime_provider,
    )

    providers = tuple(str(value) for value in status.providers)
    if "CUDAExecutionProvider" in providers:
        mode = "cuda"
    elif "DmlExecutionProvider" in providers:
        mode = "dml"
    elif "CPUExecutionProvider" in providers:
        mode = "cpu"
    else:
        return False
    verified, _detail = verify_runtime_provider(runtime_install_plan(mode))
    return verified


def inspect_model_inventory(config: Any) -> ModelInventory:
    """Inspect configured local model identities without staging or inference.

    Per-role readiness and locations come from the shared status authority
    (`inference.model.status`) — the same records `daecore models status`
    reports — so the assurance ledger and the operator command can never
    disagree about what counts as ready."""
    from daecore import storage
    from daecore.inference.classifier import CLASSIFIER_BUNDLE, _resolve_model_dir
    from daecore.inference.model.registry import embed_model_fingerprint
    from daecore.inference.model.status import (
        classifier_status,
        embedder_status,
        reranker_status,
    )

    embedder = str(config.embedder_model)
    reranker = str(config.reranker_model)
    valid_policy = (
        storage.model_is_allowed(embedder, storage.ALLOWED_EMBEDDER_MODELS)
        and storage.model_is_allowed(reranker, storage.ALLOWED_RERANKER_MODELS)
    )
    embedder_record = embedder_status(config)
    reranker_record = reranker_status(config)
    classifier_record = classifier_status()
    embedder_ready = valid_policy and embedder_record.ready
    reranker_applicable = reranker_record.applicable
    reranker_ready = valid_policy and reranker_applicable and reranker_record.ready
    classifier_ready = classifier_record.ready

    classifier_dir = _resolve_model_dir()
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
    }
    required = 1 + int(reranker_applicable)
    ready = int(embedder_ready) + int(reranker_ready)
    return ModelInventory(
        configured_models=3,
        required_models=required,
        required_ready_models=ready,
        ready_models=ready + int(classifier_ready),
        artifact_ready_models=ready + int(classifier_ready),
        classifier_ready=classifier_ready,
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

    def observe_deep(self, health: HealthContract, _plan: Any) -> ProviderResult:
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
            return self._result(
                ObservationVerdict.FAIL,
                "model_functional_probe_failed",
                counts,
            )
        if not inventory.classifier_ready:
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
        if not inventory.classifier_ready:
            return self._result(ObservationVerdict.WARN, "classifier_model_unavailable", counts)
        if not inventory.reranker_applicable:
            return self._result(
                ObservationVerdict.WARN,
                "reranker_provider_unavailable",
                counts,
            )
        return self._result(ObservationVerdict.PASS, "model_inventory_verified", counts)

    def deep_estimate(self, health: HealthContract) -> DeepEstimate:
        self._require_health(health)
        inventory = self._inventory_supplier()
        graph_identities = {
            role: path_identity(path) if path is not None else {"state": "absent"}
            for role, path in _model_graphs(self._config, inventory)
        }
        work = sum(
            int(identity.get("size", 0))
            for identity in graph_identities.values()
            if identity.get("state") == "file"
        )
        return DeepEstimate(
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

    def observe_deep(self, health: HealthContract, _plan: Any) -> ProviderResult:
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
        providers = tuple(str(value) for value in status.providers)
        accelerated = sum(
            provider != "CPUExecutionProvider" for provider in providers
        )
        counts = {
            "available_providers": len(providers),
            "accelerated_providers": accelerated,
            "gpu_hardware": int(bool(status.gpu_hardware_detected)),
        }
        if status.import_error:
            return self._result(ObservationVerdict.FAIL, "runtime_provider_unavailable", counts)
        if status.shadowed_provider_package:
            return self._result(ObservationVerdict.FAIL, "runtime_provider_shadowed", counts)
        if not status.gpu_hardware_detected:
            return self._result(
                ObservationVerdict.NOT_APPLICABLE,
                "acceleration_hardware_unavailable",
                counts,
            )
        if not accelerated:
            return self._result(ObservationVerdict.WARN, "acceleration_not_active", counts)
        return self._result(ObservationVerdict.PASS, "acceleration_verified", counts)

    def deep_estimate(self, health: HealthContract) -> DeepEstimate:
        self._require_health(health)
        status = self._status_supplier()
        material = {
            "schema": "daecore.acceleration-assurance.v1",
            "providers": sorted(str(value) for value in status.providers),
            "hardware": bool(status.gpu_hardware_detected),
            "platform": str(status.platform),
            "import_error": bool(status.import_error),
            "shadowed": bool(status.shadowed_provider_package),
        }
        return DeepEstimate(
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
