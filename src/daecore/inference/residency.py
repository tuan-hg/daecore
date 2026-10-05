"""Build residency from the same live capacities that admit native batches.

Planning is advisory until the executor rechecks capacity under its lease.
Unknown evidence keeps the selected placement and permits one row. Only a
measured shortfall can send an eligible build through the offline fence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum

from daecore.inference.memory_budget import Capacity


class BuildClass(str, Enum):
    DELTA = 'delta'
    FULL = 'full'
    COLD = 'cold'
    CLASSIFIER_HEAVY = 'classifier-heavy'


class ResidencyMode(str, Enum):
    CORESIDENT = 'coresident'
    SEQUENTIAL = 'sequential'
    SEQUENTIAL_CPU_CLASSIFIER = 'sequential-cpu-classifier'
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
    host_classifier: ModelNeed
    device_embedder: ModelNeed
    device_classifier: ModelNeed
    embedder_target: str = 'accelerator'

    def needs(self, *, host: bool, together: bool):
        first, second = ((self.host_embedder, self.host_classifier) if host else
                         (self.device_embedder, self.device_classifier))
        if first.working is None or second.working is None:
            return None
        if together:
            return first.resident + second.resident + max(first.workspace, second.workspace)
        return max(first.working, second.working)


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


def decide(build_class: BuildClass, memory: BuildMemory, *, override=None) -> ResidencyDecision:
    """Pure residency choice; never infer a CPU placement from memory pressure."""
    target = memory.embedder_target
    legs = [(memory.host, True)] + ([(memory.device, False)] if memory.device else [])
    unknown = any(not capacity.known or memory.needs(host=host, together=False) is None
                  for capacity, host in legs)
    short = any(capacity.known and memory.needs(host=host, together=False) is not None
                and memory.needs(host=host, together=False) > capacity.available_bytes
                for capacity, host in legs)
    together = not unknown and all(memory.needs(host=host, together=True) <= capacity.available_bytes
                                  for capacity, host in legs)
    mode, rule, reason = ResidencyMode.SEQUENTIAL, 'sequential-fit', 'The live budget fits one model at a time.'
    if short:
        if build_class is BuildClass.DELTA:
            rule, reason = 'delta-memory-pressure', 'The incremental build keeps its placement under memory pressure.'
        else:
            mode, rule, reason = (ResidencyMode.OFFLINE_REQUIRED, 'memory-insufficient',
                                  'The live memory budget is below the requirement for one model and its batch.')
    elif unknown:
        rule, reason = 'capacity-unknown', 'Capacity is unknown; the build keeps its placement and attempts one row at a time.'
    elif together and target != 'cpu':
        mode, rule, reason = ResidencyMode.CORESIDENT, 'coresident-fit', 'The live budget fits both resident models and one executing batch.'
    overrides = {'coresident': ResidencyMode.CORESIDENT, 'sequential': ResidencyMode.SEQUENTIAL,
                 'cpu': ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER, 'offline': ResidencyMode.OFFLINE_REQUIRED}
    override = override if override in overrides else None
    if override is not None:
        mode, rule = overrides[override], 'override-' + override
        reason = 'Operator override selects ' + mode.value + ' residency; native admission still checks the live budget.'
    host_need = memory.needs(host=True, together=False)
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
