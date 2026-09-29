"""Pure residency decision: where the embedder and classifier run during a build.

A build may hold two ONNX models — the embedder and the comprehension
classifier. A single small accelerator cannot always host both at once, and a
momentary free-VRAM reading can lie under contention, so this module turns an
observed :class:`~daecore.inference.accelerator.MemorySnapshot` plus explicit
reserves into one of four residency modes. :func:`decide` is a PURE function: no
probing, no env reads, no clocks — every input is passed in, so the same inputs
always yield the same decision and tests pin exact branches by rule id.

The memory probe and the env-aware reserve defaults live at the edges
(:func:`resolve_reserves`, and ``probe_memory_snapshot`` in ``accelerator``);
``decide`` stays deterministic in the middle so a build planner can log,
replay, and unit-test a decision without a GPU.

Downstream layers import the public names here verbatim — see ``__all__``.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from daecore import envconf
from daecore.inference.accelerator import MemorySnapshot

# === Measured model footprints (MiB) ===
#
# Conservative WORKING/IDLE anchors measured on the reference bundles at the
# calibration geometry. WORKING is the peak during compute; IDLE is the resident
# artifact when loaded but not computing. These are measured observations, NOT
# guarantees — the reserves below absorb the drift between a point measurement
# and a live build, which is why the fit checks compare against (free - reserve)
# and never against raw free.
EMBEDDER_WORKING_MB = 1536.0    # ~1.5 GiB working (top of the measured 1.2-1.5 range)
EMBEDDER_IDLE_MB = 143.0        # resident embedder artifact
CLASSIFIER_WORKING_MB = 1434.0  # ~1.4 GiB working
CLASSIFIER_IDLE_MB = 571.0      # resident classifier artifact
# CPU ONNX inference has a different memory shape from accelerator inference:
# its allocator retains host-side attention arenas.  This is the conservative
# admission envelope for the CPU batch cap applied by the indexer.  The value
# intentionally exceeds the scaled observation from a 1024-token batch of 64;
# it is an admission bound, not the model artifact size.
CPU_EMBEDDER_WORKING_MB = 4096.0
# A processor-only build that cannot afford the normal batch can still make
# safe forward progress at batch 1.  Keep a separate conservative envelope for
# that rung instead of lowering the normal-batch estimate for every build.
# The installed CPU runtime peaks below 0.5 GiB for one maximum-length passage
# at batch 1.  The sequential classifier is the larger measured stage at about
# 1.4 GiB, so a 2 GiB envelope still leaves more than 500 MiB of stage-local
# drift while the separate 2 GiB host reserve remains untouched.
CPU_EMBEDDER_CONSTRAINED_WORKING_MB = 2048.0
CPU_EMBEDDER_CONSTRAINED_BATCH = 1

# Coresident peak: the embedder computes while the classifier sits resident-idle
# (the pipeline never peaks both working at once). This is the larger of the two
# resident-plus-working pairings, so it is the conservative coresident cost.
_CORESIDENT_NEED_MB = EMBEDDER_WORKING_MB + CLASSIFIER_IDLE_MB   # 2107
# Sequential peak: one model on the accelerator at a time.
_SEQUENTIAL_NEED_MB = max(EMBEDDER_WORKING_MB, CLASSIFIER_WORKING_MB)  # 1536

# === Reserves ===
DEFAULT_VRAM_RESERVE_MB = 1024.0
DEFAULT_VRAM_RESERVE_FRACTION = 0.10
DEFAULT_RAM_RESERVE_MB = 2048.0

# === Thresholds ===
# Free VRAM is quantized DOWN to this step before every comparison. A raw
# free-VRAM reading jitters by tens of MiB between samples; quantizing down makes
# the decision deterministic and biases toward the safe side (never rounds a
# borderline host UP into a mode it cannot sustain).
QUANTUM_MB = 256.0
# A total >= this is "roomy" enough to trust the free reading for coresidency
# without a measured profile — well clear of the coresident working estimate, so
# transient allocations do not tip it over. Smaller hosts need a proven profile.
CORESIDENT_MIN_TOTAL_MB = 12.0 * 1024.0   # 12 GiB
# With free VRAM unknown, a total at/above this is trusted for SEQUENTIAL.
UNKNOWN_FREE_MIN_TOTAL_MB = 16.0 * 1024.0  # 16 GiB

RESIDENCY_PROFILE_VERSION = 1


class BuildClass(str, Enum):
    """The kind of build work being planned.

    Only ``DELTA`` is NOT escalation-eligible: an incremental update must never
    be told to go offline (it degrades to the least-restrictive non-offline
    mode instead). The rest may escalate to ``OFFLINE_REQUIRED``.
    """

    DELTA = "delta"
    FULL = "full"
    COLD = "cold"
    REEMBED = "reembed"
    CLASSIFIER_HEAVY = "classifier-heavy"


class ResidencyMode(str, Enum):
    """Where the two models run for this build.

    Ordered from least to most restrictive; when host memory is short the RAM
    leg descends this ladder to the first mode whose declared need fits.
    """

    CORESIDENT = "coresident"
    SEQUENTIAL = "sequential"
    SEQUENTIAL_CPU_CLASSIFIER = "sequential-cpu-classifier"
    OFFLINE_REQUIRED = "offline-required"


# Escalation ladder, least → most restrictive. The RAM leg indexes this.
_LADDER = (
    ResidencyMode.CORESIDENT,
    ResidencyMode.SEQUENTIAL,
    ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER,
    ResidencyMode.OFFLINE_REQUIRED,
)

# Host-RAM working estimate per mode (MiB). Deliberately monotonically
# non-increasing down the ladder, so the RAM leg's descent always relieves host
# RAM and the first rung that fits is the least restrictive admissible mode:
#   CORESIDENT (2970) > SEQUENTIAL (1536) == SEQUENTIAL_CPU_CLASSIFIER (1536) > 0
# CORESIDENT stages both models through host RAM; SEQUENTIAL peaks at the larger
# single model (the embedder). CPU-classifier also uses sequential session
# lifetimes: moving classifier inference to the processor relieves accelerator
# pressure, not the embedder's host working set. OFFLINE defers the work entirely.
_MODE_RAM_NEED_MB = {
    ResidencyMode.CORESIDENT: EMBEDDER_WORKING_MB + CLASSIFIER_WORKING_MB,   # 2970
    ResidencyMode.SEQUENTIAL: max(EMBEDDER_WORKING_MB, CLASSIFIER_WORKING_MB),  # 1536
    ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER: max(
        EMBEDDER_WORKING_MB, CLASSIFIER_WORKING_MB
    ),                                                                       # 1536
    ResidencyMode.OFFLINE_REQUIRED: 0.0,
}

# The processor-only floor. Read after the offline fence has stopped the
# daemon and re-probed, it is final; read from a live build it only means
# the fence is worth entering, because the daemon's own working set is
# host RAM this measurement still counted as taken.
HOST_MEMORY_FLOOR_RULE = "cpu-host-memory-insufficient"
CPU_CONSTRAINED_RULE = "cpu-sequential-constrained-fit"

# Neutral, number-free, path-free operator sentences. Kept free of raw telemetry
# so ResidencyEscalationRequired can surface str(decision.reason) directly.
_REASONS = {
    "coresident-roomy": "Free accelerator memory holds the embedder and classifier together, so both stay resident.",
    "coresident-profile": "A measured profile proves the embedder and classifier fit together on this host, so both stay resident.",
    "sequential-fit": "Free accelerator memory holds one model at a time, so the build loads them sequentially.",
    "sequential-cpu-classifier-fit": "Free accelerator memory holds the embedder but not the classifier, so the classifier runs on the processor.",
    "sequential-unknown-free-large-total": "Free accelerator memory is unknown but total capacity is ample, so the build loads models sequentially.",
    "delta-cpu-classifier-unknown-free": "Accelerator headroom is unknown, so the incremental build keeps the classifier on the processor.",
    "delta-cpu-classifier-vram": "Free accelerator memory is too low to hold a model, so the incremental build keeps the classifier on the processor.",
    "offline-unknown-free-constrained": "Accelerator headroom cannot be confirmed on a constrained host, so this build requires the offline maintenance path.",
    "offline-vram-exhausted": "Free accelerator memory is too low to hold a model, so this build requires the offline maintenance path.",
    "ram-escalation-sequential": "Host memory is too low to stage both models, so the build steps down to loading them sequentially.",
    "ram-escalation-cpu-classifier": "Host memory is too low for the selected residency, so the classifier steps down to the processor.",
    "ram-escalation-offline": "Host memory is below what the smallest live residency for this build needs.",
    "ram-pressure-delta-floor": "Host memory is below the working estimate for every residency the incremental build may use, so it proceeds with the classifier on the processor despite memory pressure.",
    "override-coresident": "Operator override forces coresident residency, which may exceed available memory.",
    "override-sequential": "Operator override forces sequential residency, which may exceed available memory.",
    "override-cpu": "Operator override forces the classifier onto the processor.",
    "override-offline": "Operator override forces the offline maintenance path.",
    "cpu-sequential-fit": "Host memory can run the processor-only embedder and classifier sequentially.",
    CPU_CONSTRAINED_RULE: "Host memory can run processor-only embedding with a reduced batch.",
    "cpu-host-memory-insufficient": "Host memory is below what a processor-only build needs.",
    "cpu-host-memory-pressure-delta-floor": "Host memory is below the processor-only working estimate, so the incremental build proceeds under explicit memory pressure.",
}

# `ram-escalation-<destination>` records that host RAM moved the build down to
# a destination whose own declared need is satisfied (offline defers instead).
# The sibling id `ram-pressure-delta-floor` is NOT in this family: it marks a
# DELTA admitted at its floor while still short of the floor's declared need.
_RAM_ESCALATION_RULE = {
    ResidencyMode.SEQUENTIAL: "ram-escalation-sequential",
    ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER: "ram-escalation-cpu-classifier",
    ResidencyMode.OFFLINE_REQUIRED: "ram-escalation-offline",
}

# The two rules that floor a build on host RAM alone. Either way the
# smallest rung the build may use does not fit beside the reserve, so
# the only live remedy is entering the offline fence (which re-probes
# with the daemon stopped) and the only in-fence remedy is freeing host
# memory. Keyed to the need the missing amount is measured against: the
# processor-only embedder for a CPU-target build, the smallest live
# rung for an accelerator-target one.
HOST_MEMORY_FLOOR_NEED_MB: dict[str, float] = {
    HOST_MEMORY_FLOOR_RULE: CPU_EMBEDDER_CONSTRAINED_WORKING_MB,
    _RAM_ESCALATION_RULE[ResidencyMode.OFFLINE_REQUIRED]: _MODE_RAM_NEED_MB[
        ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER
    ],
}

_OVERRIDE_MODE = {
    "coresident": ResidencyMode.CORESIDENT,
    "sequential": ResidencyMode.SEQUENTIAL,
    "cpu": ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER,
    "offline": ResidencyMode.OFFLINE_REQUIRED,
}


@dataclass(frozen=True)
class ResidencyDecision:
    """The immutable outcome of :func:`decide` — mode plus the evidence for it.

    ``rule`` is a short stable ASCII id naming the exact branch that fired, so
    tests and telemetry pin a decision without string-matching the prose
    ``reason``.
    """

    mode: ResidencyMode
    rule: str
    reason: str
    build_class: BuildClass
    vram_total_mb: float | None
    vram_free_mb: float | None
    ram_total_mb: float | None
    ram_available_mb: float | None
    vram_reserve_mb: float
    ram_reserve_mb: float
    quantized_free_mb: float | None
    profile_used: bool
    override: str | None
    embedder_target: str = "accelerator"

    def to_payload(self) -> dict:
        """A JSON-safe dict of the whole decision (enums as their string values)."""
        return {
            "mode": self.mode.value,
            "rule": self.rule,
            "reason": self.reason,
            "build_class": self.build_class.value,
            "vram_total_mb": self.vram_total_mb,
            "vram_free_mb": self.vram_free_mb,
            "ram_total_mb": self.ram_total_mb,
            "ram_available_mb": self.ram_available_mb,
            "vram_reserve_mb": self.vram_reserve_mb,
            "ram_reserve_mb": self.ram_reserve_mb,
            "quantized_free_mb": self.quantized_free_mb,
            "profile_used": self.profile_used,
            "override": self.override,
            "embedder_target": self.embedder_target,
        }


@dataclass(frozen=True)
class ResidencyProfile:
    """A measured host capability record. A profile can only WIDEN a decision
    (enable coresidency on a constrained/unknown-total host), never narrow one."""

    version: int
    perf_sig: str
    coresident_proven: bool
    measured_at: float


class ResidencyEscalationRequired(RuntimeError):
    """A resource-heavy build requires the offline maintenance path.

    Carries the :class:`ResidencyDecision` (``.decision``) so a caller catching
    this can read ``.decision.mode`` / ``.decision.rule`` and act. ``str()`` is
    the decision's neutral one-sentence reason — no raw hardware telemetry, no
    private paths — safe to show an operator verbatim.
    """

    def __init__(self, decision: ResidencyDecision) -> None:
        self.decision = decision
        super().__init__(decision.reason)


def host_memory_shortfall_mb(decision: ResidencyDecision) -> float | None:
    """Host memory the floored build still needs, else ``None``.

    Only the host-RAM floors report a shortfall, and it means different
    things either side of the offline fence. Read inside the fence the daemon
    has already been stopped and memory re-probed, so the floor is final and
    the number says what would have to change before any rerun helps. Read
    from a live build it is not final at all — entering the fence frees the
    daemon's own working set — and there the same rule only means the fence is
    worth entering. ``None`` when host memory went unmeasured: a shortfall
    nobody can quantify is not a number to put in front of anyone.
    """
    need = HOST_MEMORY_FLOOR_NEED_MB.get(decision.rule)
    if need is None:
        return None
    available = decision.ram_available_mb
    if available is None:
        return None
    return max(0.0, need + decision.ram_reserve_mb - available)


def _quantize_down(free_mb: float) -> float:
    """Round free VRAM DOWN to a QUANTUM_MB step (see QUANTUM_MB rationale)."""
    return math.floor(free_mb / QUANTUM_MB) * QUANTUM_MB


def _decision(
    *,
    mode: ResidencyMode,
    rule: str,
    build_class: BuildClass,
    snapshot: MemorySnapshot,
    vram_reserve_mb: float,
    ram_reserve_mb: float,
    quantized_free_mb: float | None,
    profile_used: bool,
    override: str | None,
    embedder_target: str,
) -> ResidencyDecision:
    return ResidencyDecision(
        mode=mode,
        rule=rule,
        reason=_REASONS[rule],
        build_class=build_class,
        vram_total_mb=snapshot.vram_total_mb,
        vram_free_mb=snapshot.vram_free_mb,
        ram_total_mb=snapshot.ram_total_mb,
        ram_available_mb=snapshot.ram_available_mb,
        vram_reserve_mb=vram_reserve_mb,
        ram_reserve_mb=ram_reserve_mb,
        quantized_free_mb=quantized_free_mb,
        profile_used=profile_used,
        override=override,
        embedder_target=embedder_target,
    )


def embedder_target_for_providers(providers) -> str:
    """Classify requested ONNX providers as accelerator-backed or CPU-only."""
    accelerated = {"WebGpuExecutionProvider", "CUDAExecutionProvider"}
    return "accelerator" if accelerated.intersection(providers or ()) else "cpu"


def _normalize_override(override: str | None) -> str | None:
    """Map a raw DAECORE_RESIDENCY token to a forced key, or None for auto.

    Unknown tokens fall through to auto rather than raising — decide() never
    raises.
    """
    if not override:
        return None
    token = str(override).strip().lower()
    if token in ("", "auto"):
        return None
    return token if token in _OVERRIDE_MODE else None


def _apply_ram_leg(
    mode: ResidencyMode,
    rule: str,
    build_class: BuildClass,
    snapshot: MemorySnapshot,
    ram_reserve_mb: float,
) -> tuple[ResidencyMode, str]:
    """Descend the ladder until a mode's declared host-RAM need fits the budget.

    Returns the (possibly unchanged) ``(mode, rule)``. The contract is "never
    admit a mode whose declared host-memory need exceeds the available budget":
    a single step down is not enough, because the budget can undershoot several
    rungs at once and a build admitted into an unfitting mode can exhaust host
    memory instead of escalating. The per-mode needs are monotonically
    non-increasing down the ladder, so the first rung that fits is the least
    restrictive admissible mode. OFFLINE_REQUIRED defers the work and claims no
    build-time budget, so it always terminates the descent for
    escalation-eligible classes. DELTA must never be sent offline; its floor is
    SEQUENTIAL_CPU_CLASSIFIER (the least-RAM non-offline mode), and when even
    that need exceeds the budget the build is admitted there under the distinct
    ``ram-pressure-delta-floor`` rule, which records the shortfall instead of
    presenting the admission as a fit.
    """
    available = snapshot.ram_available_mb
    if available is None:
        return mode, rule  # unknown RAM: no basis to escalate
    budget = available - ram_reserve_mb
    if budget >= _MODE_RAM_NEED_MB[mode]:
        return mode, rule
    for stepped in _LADDER[_LADDER.index(mode) + 1:]:
        if stepped is ResidencyMode.OFFLINE_REQUIRED:
            if build_class is BuildClass.DELTA:
                return (
                    ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER,
                    "ram-pressure-delta-floor",
                )
            return stepped, _RAM_ESCALATION_RULE[stepped]
        if budget >= _MODE_RAM_NEED_MB[stepped]:
            return stepped, _RAM_ESCALATION_RULE[stepped]
    return mode, rule  # already terminal (OFFLINE_REQUIRED): deferral needs no budget


def decide(
    build_class: BuildClass,
    snapshot: MemorySnapshot,
    *,
    vram_reserve_mb: float,
    ram_reserve_mb: float,
    profile: ResidencyProfile | None = None,
    override: str | None = None,
    embedder_target: str = "accelerator",
) -> ResidencyDecision:
    """Decide the residency mode. Pure: no I/O, no clocks, never raises.

    Reserves are supplied by the caller (see :func:`resolve_reserves`) so this
    function is a deterministic function of its arguments alone.
    """
    embedder_target = "cpu" if embedder_target == "cpu" else "accelerator"
    forced = _normalize_override(override)
    free = snapshot.vram_free_mb
    quantized = _quantize_down(free) if free is not None else None

    if forced is not None:
        mode = _OVERRIDE_MODE[forced]
        return _decision(
            mode=mode,
            rule=f"override-{forced}",
            build_class=build_class,
            snapshot=snapshot,
            vram_reserve_mb=vram_reserve_mb,
            ram_reserve_mb=ram_reserve_mb,
            quantized_free_mb=quantized,
            profile_used=False,
            override=forced,
            embedder_target=embedder_target,
        )

    if embedder_target == "cpu":
        available = snapshot.ram_available_mb
        budget = None if available is None else available - ram_reserve_mb
        if budget is not None and budget >= CPU_EMBEDDER_WORKING_MB:
            mode, rule = ResidencyMode.SEQUENTIAL, "cpu-sequential-fit"
        elif (
            budget is not None
            and budget >= CPU_EMBEDDER_CONSTRAINED_WORKING_MB
        ):
            mode, rule = ResidencyMode.SEQUENTIAL, CPU_CONSTRAINED_RULE
        elif build_class is BuildClass.DELTA:
            mode, rule = (
                ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER,
                "cpu-host-memory-pressure-delta-floor",
            )
        else:
            mode, rule = (
                ResidencyMode.OFFLINE_REQUIRED,
                HOST_MEMORY_FLOOR_RULE,
            )
        return _decision(
            mode=mode,
            rule=rule,
            build_class=build_class,
            snapshot=snapshot,
            vram_reserve_mb=vram_reserve_mb,
            ram_reserve_mb=ram_reserve_mb,
            quantized_free_mb=quantized,
            profile_used=False,
            override=None,
            embedder_target=embedder_target,
        )

    total = snapshot.vram_total_mb
    profile_used = False

    if quantized is not None:
        budget = quantized - vram_reserve_mb
        roomy = total is not None and total >= CORESIDENT_MIN_TOTAL_MB
        proven = profile is not None and profile.coresident_proven
        if _CORESIDENT_NEED_MB <= budget and (roomy or proven):
            if roomy:
                mode, rule = ResidencyMode.CORESIDENT, "coresident-roomy"
            else:
                mode, rule = ResidencyMode.CORESIDENT, "coresident-profile"
                profile_used = True
        elif _SEQUENTIAL_NEED_MB <= budget:
            mode, rule = ResidencyMode.SEQUENTIAL, "sequential-fit"
        elif EMBEDDER_WORKING_MB <= budget:
            # UNREACHABLE under the current anchors (EMBEDDER_WORKING_MB >=
            # CLASSIFIER_WORKING_MB, so _SEQUENTIAL_NEED_MB == EMBEDDER_WORKING_MB
            # and the branch above already fired). Kept for structural fidelity
            # with the decision table: if the classifier ever becomes the larger
            # model, this is the "embedder fits, classifier does not" path.
            mode, rule = (
                ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER,
                "sequential-cpu-classifier-fit",
            )
        elif build_class is BuildClass.DELTA:
            mode, rule = (
                ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER,
                "delta-cpu-classifier-vram",
            )
        else:
            mode, rule = ResidencyMode.OFFLINE_REQUIRED, "offline-vram-exhausted"
    else:
        # Free VRAM unknown: lean on total capacity only.
        if total is not None and total >= UNKNOWN_FREE_MIN_TOTAL_MB:
            mode, rule = ResidencyMode.SEQUENTIAL, "sequential-unknown-free-large-total"
        elif build_class is BuildClass.DELTA:
            mode, rule = (
                ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER,
                "delta-cpu-classifier-unknown-free",
            )
        else:
            mode, rule = ResidencyMode.OFFLINE_REQUIRED, "offline-unknown-free-constrained"

    # RAM leg: host memory can force the mode down the ladder (auto path only —
    # an override is documented as able to overcommit and skips this).
    mode, rule = _apply_ram_leg(mode, rule, build_class, snapshot, ram_reserve_mb)

    return _decision(
        mode=mode,
        rule=rule,
        build_class=build_class,
        snapshot=snapshot,
        vram_reserve_mb=vram_reserve_mb,
        ram_reserve_mb=ram_reserve_mb,
        quantized_free_mb=quantized,
        profile_used=profile_used,
        override=None,
        embedder_target=embedder_target,
    )


def _env_reserve(name: str) -> int:
    """Read an int reserve override; 0 (or unreadable) means 'auto'."""
    try:
        return int(envconf.get(name) or 0)
    except (TypeError, ValueError):
        return 0


def resolve_reserves(snapshot: MemorySnapshot) -> tuple[float, float]:
    """Env-aware (VRAM, RAM) reserves in MiB for :func:`decide`.

    VRAM default = ``max(1024, 10% of total)`` when total is known, else 1024.
    RAM default = 2048. ``DAECORE_VRAM_RESERVE_MB`` / ``DAECORE_RAM_RESERVE_MB``
    override unconditionally when > 0 (0 = auto). This is the one env-reading
    seam; :func:`decide` itself stays pure.
    """
    vram_override = _env_reserve("DAECORE_VRAM_RESERVE_MB")
    if vram_override > 0:
        vram_reserve = float(vram_override)
    elif snapshot.vram_total_mb is not None:
        vram_reserve = max(
            DEFAULT_VRAM_RESERVE_MB,
            DEFAULT_VRAM_RESERVE_FRACTION * snapshot.vram_total_mb,
        )
    else:
        vram_reserve = DEFAULT_VRAM_RESERVE_MB

    return vram_reserve, ram_reserve_mb()


def ram_reserve_mb() -> float:
    """Host memory kept free of model working sets and the search cache: the override when set, else the default."""
    override = _env_reserve("DAECORE_RAM_RESERVE_MB")
    return float(override) if override > 0 else DEFAULT_RAM_RESERVE_MB


def load_residency_profile(path) -> ResidencyProfile | None:
    """Load a residency profile, or None if missing/corrupt/incomplete.

    A stale, truncated, or hand-edited profile must never crash a build
    decision, so every failure mode collapses to None.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        version = int(data["version"])
        if version != RESIDENCY_PROFILE_VERSION:
            # A record stamped with a different schema version cannot be trusted
            # to mean what this reader assumes; ignore it rather than misread it.
            return None
        return ResidencyProfile(
            version=version,
            perf_sig=str(data["perf_sig"]),
            coresident_proven=bool(data["coresident_proven"]),
            measured_at=float(data["measured_at"]),
        )
    except (OSError, ValueError, TypeError, KeyError):
        return None


def profile_for_embedder(
    profile: ResidencyProfile | None,
    embedder_model: str | None,
) -> ResidencyProfile | None:
    """Return *profile* only when it was measured for *embedder_model*.

    Both the CLI pre-admission decision and the build-time re-probe apply this
    filter. Otherwise an old model's proof can admit a live build that the
    kernel immediately escalates, making automatic offline routing impossible.
    """
    model = str(embedder_model or "").strip()
    if profile is None or not model:
        return None
    return profile if profile.perf_sig.startswith(f"{model}|") else None


def save_residency_profile(path, profile: ResidencyProfile) -> bool:
    """Write a residency profile atomically (tmp file in the same dir + replace),
    so a reader never observes a half-written profile."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    payload = json.dumps(
        {
            "version": profile.version,
            "perf_sig": profile.perf_sig,
            "coresident_proven": profile.coresident_proven,
            "measured_at": profile.measured_at,
        },
        indent=2,
    )
    from daecore._atomic_file import atomic_write_bytes

    return atomic_write_bytes(path, (payload + "\n").encode("utf-8"))


__all__ = [
    "BuildClass",
    "ResidencyMode",
    "ResidencyDecision",
    "ResidencyProfile",
    "RESIDENCY_PROFILE_VERSION",
    "ResidencyEscalationRequired",
    "HOST_MEMORY_FLOOR_RULE",
    "host_memory_shortfall_mb",
    "decide",
    "resolve_reserves",
    "load_residency_profile",
    "profile_for_embedder",
    "save_residency_profile",
    "embedder_target_for_providers",
    "EMBEDDER_WORKING_MB",
    "EMBEDDER_IDLE_MB",
    "CLASSIFIER_WORKING_MB",
    "CLASSIFIER_IDLE_MB",
    "CPU_EMBEDDER_WORKING_MB",
    "CPU_EMBEDDER_CONSTRAINED_BATCH",
    "CPU_EMBEDDER_CONSTRAINED_WORKING_MB",
    "CPU_CONSTRAINED_RULE",
    "DEFAULT_VRAM_RESERVE_MB",
    "DEFAULT_RAM_RESERVE_MB",
    "ram_reserve_mb",
    "QUANTUM_MB",
]
