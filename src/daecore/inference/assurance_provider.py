"""Feature-owned assurance providers for inference and acceleration."""
from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import ExitStack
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
from daecore.inference.execution import AcceleratorError
from daecore.inference.hardware import CPU_PROVIDER
from daecore.time_utils import utc_now

# The CPU work an accelerated realization may borrow. ONNX Runtime keeps a
# graph's shape assembly and mask construction on CPU under Vulkan and CUDA
# alike: on both release reranker graphs it is the same 97 nodes (Concat,
# Gather, Unsqueeze, Equal, Where) over int64/bool vectors of at most five
# elements, whatever the sequence length. The proof bounds what a CPU node
# moves, not what it is called: every tensor it reads or writes must be a
# tiny integer/bool vector, or one float scalar. The scalar allowance exists
# because a graph that derives its attention scale from a dimension (the
# release classifier's DeBERTa encoder) carries that one number through
# Cast, Mul, and Sqrt on CPU beside the shape math it came from; an
# activation always has more than one element, so a float vector of any
# size still reads as provider fallback. An operator-name list would pass a
# real embedding lookup or a float Cast/Slice round trip of a whole
# activation tensor, which is exactly what a partial provider fallback looks
# like, and would refuse the harmless Range or Sub a future runtime export
# assembles a mask with. Shape and Size read a tensor's metadata; only what
# they produce is bounded.
_METADATA_ONLY_OPS = frozenset({'Shape', 'Size'})
_SHAPE_VALUE_DTYPES = frozenset({'bool', 'int32', 'int64'})
_SCALAR_VALUE_DTYPES = frozenset({'float', 'float16', 'double', 'bfloat16'})
_SHAPE_VALUE_MAX_ELEMENTS = 16


def accelerator_label(provider: str) -> str:
    """The operator-facing name of an execution provider."""
    from daecore.inference.accelerator import _ACCEL_PROVIDER_LABELS

    return _ACCEL_PROVIDER_LABELS.get(
        provider, provider.removesuffix('ExecutionProvider'),
    )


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
    failures: tuple[str, ...] = ()


def _embedder_anchor(model_id: str) -> Path | None:
    from daecore.inference.model.registry import staged_embed_onnx_path

    return staged_embed_onnx_path(model_id)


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
    deep proof must execute the route serving actually uses, not a CPU
    stand-in — filtered by each artifact's own registered exclusions.
    """
    from daecore.inference.model.registry import filter_embed_providers
    from daecore.inference.providers import (
        bulk_classifier_providers,
        embedder_providers,
        query_path_providers,
        rerank_providers,
        write_classifier_providers,
    )
    from daecore.inference.roles.classifier_artifacts import (
        filter_classifier_providers,
        resolve_model_dir,
    )

    embedder = str(config.embedder_model)
    embedder_graph = _resolve_onnx_graph(_embedder_anchor(embedder))
    classifier_graph = _resolve_onnx_graph(resolve_model_dir())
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
        add(
            "write-classifier",
            classifier_graph,
            filter_classifier_providers(write_classifier_providers()),
        )
    return tuple(graphs)


def placement_failure(
    path: Path,
    providers: tuple[str, ...] | list[str] | None = None,
) -> str | None:
    """Why one graph fails to prove out on ``providers``, or None when it does.

    Executes the graph with shape-compatible synthetic inputs, without
    staging. ``providers`` defaults to CPU; deep probes pass the active
    profile's per-role chain so the proof covers the realized route. The
    WHOLE probe — session construction included — runs under the shared
    user-wide scheduler, so a CPU or GPU probe never overlaps a serving
    session's ``Run()``. Native ownership is reentrant within the
    owning thread. A probe that cannot run at all — a graph that will
    not open, a session that will not build — and a provider that did not
    load are reported as that rather than as misplaced work, so the message
    tells an environment fault from a placement fault.
    """
    try:
        import numpy as np
        import onnxruntime as ort

        from daecore.inference.sessions._locked_session import device_serialization

        chain = list(providers) if providers else ["CPUExecutionProvider"]
        with device_serialization(chain):
            return _execute_probe_graph(ort, np, path, chain)
    except AcceleratorError:
        raise  # admission was unavailable; no placement proof ran
    except Exception as exc:  # noqa: BLE001 - runtime and provider exceptions are the failed proof
        return f'the probe could not run: {type(exc).__name__}: {exc}'


def _placement_profiled_provider(chain: list[str]) -> str | None:
    """The accelerated lead provider whose CPU borrowing the probe must bound.

    ONNX Runtime places a graph's shape-assembly and mask nodes on CPU under
    every accelerator; the trailing CPU entry in a realization's chain
    declares that allowance. The proof below is what keeps it an allowance
    rather than a silent whole-graph fallback, so every lead provider other
    than CPU itself is profiled: an unlisted accelerator must fail the proof
    loudly, never skip it.
    """
    if chain and chain[0] != CPU_PROVIDER:
        return chain[0]
    return None


def _execute_probe_graph(ort, np, path: Path, chain: list[str]) -> str | None:
    """Run one graph on ``chain``: None when it proves out, else the failure.

    Every fault is turned into a reason INSIDE the ``except`` clause, before
    the cleanup below runs: an in-flight traceback keeps the half-built
    native session alive, and with it the profile file ONNX Runtime opened
    at construction, which Windows will not let the temp directory drop.
    """
    with ExitStack() as work_lifetime:
        accelerated = _placement_profiled_provider(chain)
        options = None
        if accelerated is not None:
            from daecore.inference.providers import (
                _ensure_cuda_ready,
                resident_session_options,
            )

            _ensure_cuda_ready(chain)
            from daecore.paths import home
            from daecore.work import WorkArea

            profile_work = work_lifetime.enter_context(WorkArea(home()).allocate(
                'placement-probe', reason='temporary execution-provider profile',
            ))
            profile_work.payload.mkdir()
            # The profile below proves CPU borrowing and provider loading directly.
            # ORT's generic copy-node warnings add no diagnosis to this probe;
            # construction/execution errors and placement failures stay visible.
            options = resident_session_options(providers=chain, log_severity_level=3)
            options.enable_profiling = True
            options.profile_file_prefix = str(
                profile_work.payload / 'onnxruntime-profile'
            )
            if CPU_PROVIDER not in chain:
                # The serving session of a realization without a CPU allowance
                # refuses to build when any node needs CPU; the proof must be no
                # looser than that session.
                options.add_session_config_entry(
                    'session.disable_cpu_ep_fallback', '1',
                )
        from daecore.inference.memory_budget import ModelMemory
        from daecore.inference.providers import session_arguments

        memory = ModelMemory(chain[0], path)
        session = None
        profile_path = None
        try:
            try:
                # The same provider entries the serving session is built with,
                # so the proof covers the numerics the product serves.
                with memory.construction():
                    session = ort.InferenceSession(
                        str(path),
                        **session_arguments(chain, options=options),
                    )
                if accelerated is not None:
                    # ONNX Runtime builds a working CPU session when a provider
                    # library fails to load; that is an environment fault, not
                    # misplaced work, and must not read as "no node ran on CUDA".
                    realized = list(session.get_providers())
                    if accelerated not in realized:
                        return (
                            f'{accelerated} did not load; the session fell back '
                            f'to {realized}'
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
                        return (
                            f'input {item.name} has the unsupported type {item.type}'
                        )
                    shape = tuple(
                        int(dimension)
                        if isinstance(dimension, int) and dimension > 0
                        else (8 if index == 1 else 1)
                        for index, dimension in enumerate(item.shape)
                    )
                    fill = 1 if "attention_mask" in item.name.casefold() else 0
                    inputs[item.name] = np.full(shape, fill, dtype=dtype)
                with memory.batch(None, inputs):
                    outputs = session.run(None, inputs)
                if accelerated is not None:
                    profile_path = Path(session.end_profiling())
                    events = json.loads(profile_path.read_text(encoding='utf-8'))
                outputs_ok = bool(outputs) and all(
                    np.asarray(output).size > 0
                    and np.isfinite(np.asarray(output, dtype=np.float64)).all()
                    for output in outputs
                )
                if not outputs_ok:
                    return 'the graph produced empty or non-finite outputs'
                if accelerated is None:
                    return None
                return _profile_placement_failure(events, accelerated)
            except Exception as exc:  # noqa: BLE001 - the failed proof, as a reason
                return f'the probe could not run: {type(exc).__name__}: {exc}'
        finally:
            # The session holds its profile file open until profiling ends, and
            # Windows will not remove the directory while it is; every exit has
            # to release both or the temp directories accumulate.
            if session is not None and options is not None and profile_path is None:
                try:
                    session.end_profiling()
                except Exception:  # noqa: BLE001 - releasing the profile is best-effort; the verdict stands
                    pass
            session = None
            memory.released()


def _profile_placement_failure(
    events: object, accelerated_provider: str,
) -> str | None:
    """Why a run profile fails the placement proof, or None when it passes.

    Real work must run on the accelerated provider, every CPU node must move
    only tiny integer or boolean values, and no other provider may appear: a
    third provider means the session is not the chain being proved.
    """
    if not isinstance(events, list):
        return 'the run profile is not an event list'
    accelerated_nodes = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        args = event.get('args')
        if not isinstance(args, dict):
            continue
        provider = str(args.get('provider') or '')
        op_name = str(args.get('op_name') or '')
        if not provider or not op_name:
            continue
        if provider == accelerated_provider:
            accelerated_nodes += 1
        elif provider == CPU_PROVIDER:
            failure = _cpu_node_failure(args, op_name)
            if failure is not None:
                return f'{op_name} ran on CPU {failure}'
        else:
            return f'{op_name} ran on {provider}, outside the proved chain'
    if not accelerated_nodes:
        return f'no node ran on {accelerated_provider}'
    return None


def _cpu_node_failure(args: dict[str, object], op_name: str) -> str | None:
    """Why a CPU node is more than shape bookkeeping, or None when it is not.

    A node whose profile carries no tensor metadata cannot be proved either
    way and is refused as such, so the message tells a metadata gap from a
    real activation on CPU. Integer and boolean values pass as a tiny vector;
    a float passes only as a rank-0 scalar, the shape-derived scale factor
    described above, never as a vector of any length.
    """
    fields = (
        ('output_type_shape',)
        if op_name in _METADATA_ONLY_OPS
        else ('input_type_shape', 'output_type_shape')
    )
    tensors: list[object] = []
    for field in fields:
        values = args.get(field)
        if not isinstance(values, list) or not values:
            return 'without tensor metadata'
        tensors.extend(values)
    for tensor in tensors:
        if not isinstance(tensor, dict) or len(tensor) != 1:
            return 'without tensor metadata'
        dtype, shape = next(iter(tensor.items()))
        if not isinstance(shape, list) or len(shape) > 1:
            return 'over model tensors'
        if dtype in _SCALAR_VALUE_DTYPES:
            if shape:
                return 'over model tensors'
            continue
        if dtype not in _SHAPE_VALUE_DTYPES:
            return 'over model tensors'
        elements = 1
        for dimension in shape:
            if type(dimension) is not int or dimension < 0:
                return 'over model tensors'
            elements *= dimension
        if elements > _SHAPE_VALUE_MAX_ELEMENTS:
            return 'over model tensors'
    return None


def inspect_model_execution(config: Any, inventory: ModelInventory) -> ModelExecutionReport:
    """Run every locally ready configured graph without downloading artifacts.

    ``failures`` names each failing role with the probe's reason, so a
    placement fault reads as one and not as a graph that would not run.
    """
    graphs = _model_graphs(config, inventory)
    failures: list[str] = []
    for role, path, providers in graphs:
        reason = (
            'no local graph' if path is None
            else placement_failure(path, providers)
        )
        if reason is not None:
            failures.append(f'{role}: {reason}')
    return ModelExecutionReport(
        probed_models=len(graphs),
        failed_models=len(failures),
        failures=tuple(failures),
    )


def _active_runtime_python() -> str | None:
    """Probe the same serving runtime as relay and CLI spawn, or refuse."""
    import os

    from daecore.paths import home
    from daecore.relay_support.identity import select_runtime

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
    from daecore.relay_support.identity import DaemonRuntimeError

    active = active_profile()
    if active.provenance != "record":
        return False
    mode = active.profile.mode
    try:
        python = _active_runtime_python()
    except DaemonRuntimeError:
        return False
    verified, _detail = verify_runtime_provider(
        runtime_install_plan(mode),
        python_executable=python,
    )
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
    classifier_record = classifier_status()
    embedder_ready = valid_policy and embedder_record.ready
    reranker_applicable = reranker_record.applicable
    reranker_ready = valid_policy and reranker_applicable and reranker_record.ready
    classifier_ready = classifier_record.ready

    classifier_dir = resolve_model_dir()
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
            for role, path, _providers in _model_graphs(self._config, inventory)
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
        from daecore.inference.accelerator import accelerated_provider_names
        from daecore.inference.profile import active_profile, effective_suspect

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
        required = {
            "vulkan": "WebGpuExecutionProvider",
            "cuda": "CUDAExecutionProvider",
        }.get(active.profile.mode)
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

    def deep_estimate(self, health: HealthContract) -> DeepEstimate:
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
