"""Plan build residency and reclaim startup RAM from warm GPU workers."""
from __future__ import annotations

import ctypes
import sys
from dataclasses import asdict, dataclass
from enum import Enum

from daecore.inference.hardware import CUDA_PROVIDER
from daecore.inference.memory_budget import Capacity
from daecore.inference.profile import ModelRole, profile_for_mode
from daecore.inference.role_health import ROLE_HEALTH, RoleSuccess


class BuildClass(str, Enum):
    DELTA = 'delta'
    FULL = 'full'
    COLD = 'cold'


class ResidencyMode(str, Enum):
    # A build loads one model, the embedder.
    SEQUENTIAL = 'sequential'
    OFFLINE_REQUIRED = 'offline-required'


@dataclass(frozen=True)
class ModelNeed:
    """One model's measured residency (artifact bytes before load) and scratch."""

    resident: int | None
    workspace: int = 0

    @property
    def working(self):
        return None if self.resident is None else self.resident + self.workspace


@dataclass(frozen=True)
class BuildMemory:
    host: Capacity
    device: Capacity | None
    host_embedder: ModelNeed
    device_embedder: ModelNeed
    embedder_target: str = 'accelerator'

    def needs(self, *, host: bool):
        return (self.host_embedder if host else self.device_embedder).working


@dataclass(frozen=True)
class ResidencyDecision:
    mode: ResidencyMode
    rule: str
    reason: str
    build_class: BuildClass
    vram_total_mb: float | None = None
    vram_free_mb: float | None = None
    ram_total_mb: float | None = None
    ram_available_mb: float | None = None
    vram_reserve_mb: float = 0
    ram_reserve_mb: float = 0
    override: str | None = None
    embedder_target: str = 'accelerator'
    host_shortfall_mb: float | None = None
    capacity_unknown: bool = False
    batch_cap: int | None = None
    pressure: bool = False

    def to_payload(self) -> dict:
        return {**asdict(self), 'mode': self.mode.value, 'build_class': self.build_class.value}


class ResidencyEscalationRequired(RuntimeError):
    def __init__(self, decision: ResidencyDecision) -> None:
        self.decision = decision
        super().__init__(decision.reason)


def host_memory_shortfall_mb(decision: ResidencyDecision) -> float | None:
    """Known additional host capacity needed after entering the offline fence."""
    return decision.host_shortfall_mb


def _build_placement(build_class, short, unknown):
    if short:
        if build_class is BuildClass.DELTA:
            return ResidencyMode.SEQUENTIAL, 'delta-memory-pressure', 'The incremental build keeps its placement under memory pressure.'
        return (ResidencyMode.OFFLINE_REQUIRED, 'memory-insufficient',
                'The live memory budget is below the requirement for one model and its batch.')
    if unknown:
        return ResidencyMode.SEQUENTIAL, 'capacity-unknown', 'Capacity is unknown; the build keeps its placement and attempts one row at a time.'
    return ResidencyMode.SEQUENTIAL, 'sequential-fit', 'The live budget fits the embedder and one executing batch.'


def decide(build_class: BuildClass, memory: BuildMemory, *, override=None) -> ResidencyDecision:
    """Pure residency choice; never infer a CPU placement from memory pressure."""
    target = memory.embedder_target
    legs = [(memory.host, True)] + ([(memory.device, False)] if memory.device else [])
    unknown = any(not capacity.known or memory.needs(host=host) is None for capacity, host in legs)
    short = any(capacity.known and memory.needs(host=host) is not None
                and memory.needs(host=host) > capacity.available_bytes
                for capacity, host in legs)
    mode, rule, reason = _build_placement(build_class, short, unknown)
    overrides = {'sequential': ResidencyMode.SEQUENTIAL, 'offline': ResidencyMode.OFFLINE_REQUIRED}
    override = override if override in overrides else None
    if override is not None:
        mode, rule = overrides[override], 'override-' + override
        reason = 'Operator override selects ' + mode.value + ' residency; native admission still checks the live budget.'
    host_need = memory.needs(host=True)
    shortfall = (max(0, host_need - memory.host.available_bytes) / (1 << 20)
                 if host_need is not None and memory.host.known else None)
    if mode is not ResidencyMode.OFFLINE_REQUIRED or not shortfall:
        shortfall = None
    def mb(value):
        return None if value is None else value / (1 << 20)
    return ResidencyDecision(
        mode=mode, rule=rule, reason=reason, build_class=build_class,
        vram_total_mb=mb(memory.device.total_bytes) if memory.device else None,
        vram_free_mb=mb(memory.device.available_bytes) if memory.device else None,
        ram_total_mb=mb(memory.host.total_bytes), ram_available_mb=mb(memory.host.available_bytes),
        vram_reserve_mb=mb(memory.device.reserve_bytes) if memory.device else 0,
        ram_reserve_mb=mb(memory.host.reserve_bytes), override=override, embedder_target=target,
        host_shortfall_mb=shortfall, capacity_unknown=unknown,
        batch_cap=1 if unknown or short else None, pressure=unknown or short,
    )


def empty_working_set(handle: int) -> bool:
    """Use the owned Windows process handle, never a potentially recycled PID."""
    trim = ctypes.WinDLL('kernel32').K32EmptyWorkingSet
    trim.argtypes = [ctypes.c_void_p]
    trim.restype = ctypes.c_int
    return bool(trim(handle))


def _warm_session(role: ModelRole) -> RoleSuccess | None:
    evidence = ROLE_HEALTH.evidence(role)
    success = evidence.success
    if success is None or success.session is None:
        return None
    return success if evidence.failure_on(success.provider) is None else None


def _startup_mode(query: RoleSuccess, reranker: RoleSuccess) -> str | None:
    if query.provider == reranker.provider == CUDA_PROVIDER:
        return 'cuda' if query.session[1] == reranker.session[1] else None

    vulkan = profile_for_mode('vulkan')
    for role, success in ((ModelRole.QUERY_EMBEDDING, query), (ModelRole.RERANKING, reranker)):
        placement = vulkan.placement(role)
        if (success.provider, success.realization) != (placement.provider, placement.realization):
            return None
    return vulkan.mode


def trim_warmed_gpu_worker() -> str | None:
    """Return the trimmed backend only when both search roles proved their placement."""
    if sys.platform != 'win32':
        return None
    query = _warm_session(ModelRole.QUERY_EMBEDDING)
    reranker = _warm_session(ModelRole.RERANKING)
    if query is None or reranker is None:
        return None

    mode = _startup_mode(query, reranker)
    if mode is None:
        return None

    from daecore.inference.sessions.startup_trim import trim_idle_worker

    # Vulkan queries use a separate CPU worker with its own generation counter.
    cpu_generation = query.session[1] if mode == 'vulkan' else None
    if trim_idle_worker(reranker.provider, reranker.session[1], empty_working_set, cpu_generation=cpu_generation):
        return mode
    return None
