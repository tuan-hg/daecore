"""Typed vocabulary of the execution-profile authority.

An execution profile is a release-registered contract naming, for one
installation, where each of the three fixed model roles executes. The
vocabulary here is deliberately content-free: profiles, placements, and
compatibility contracts carry identities and provider names, never model
bytes, corpus text, or host telemetry.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from daecore.runtime_contracts import ACCELERATOR_REPAIR_COMMAND


class ModelRole(str, Enum):
    """The serving placements a profile must answer for.

    The three release-fixed model roles fan out into five placements because
    the embedder and classifier each serve two distinct paths whose providers
    intentionally differ: bulk corpus embedding may accelerate while the
    single query vector stays on CPU.
    """

    CORPUS_EMBEDDING = "corpus_embedding"
    QUERY_EMBEDDING = "query_embedding"
    RERANKING = "reranking"
    BULK_CLASSIFICATION = "bulk_classification"


@dataclass(frozen=True)
class RolePlacement:
    """Where one role executes under one profile.

    ``provider`` is the required lead provider. ``provider_chain`` is the exact chain sessions
    are constructed with — a trailing CPU entry is the realization's declared
    shape/control allowance, never a silent whole-graph fallback; consumers
    that require provider-only execution enforce that themselves.
    ``fallback_realizations`` names, in order, the qualified realizations the
    role falls through to when its lead provider cannot serve after its own
    bounded recovery; each is a realization key of the role's registered
    model. Classification also keeps CPU as its terminal floor whether or not
    it is listed. Query embedding falls back only to a listed realization that
    the served index's compatibility contract approves. Reranking falls back to
    a listed realization; the relevance mapping of whichever realization
    produced the scores reads them.
    """

    role: ModelRole
    provider: str
    provider_chain: tuple[str, ...]
    realization: str
    model_id: str | None
    detail: str
    fallback_realizations: tuple[str, ...] = ()


@dataclass(frozen=True)
class EmbeddingCompatibilityContract:
    """Release-owned statement of which embedding realizations share a space.

    The stored corpus vectors and the live query vector may be produced by
    different realizations only when one registered contract approves the
    exact pairing. Approval binds the pinned graph (model id, revision, graph
    file), so a future provider or graph never inherits compatibility merely
    by sharing the public model name: a new graph or a new approved pairing
    requires a new contract identity, and an index stamped with an unknown
    contract reads as incompatible. A contract approves more than one query
    realization only when their vectors were measured interchangeable
    against the same corpus vectors (the fp32 Gemma graph on CUDA and CPU);
    other graph executions do not inherit that approval.
    """

    contract_id: str
    model_id: str
    revision: str
    onnx_file: str
    approved_corpus_realizations: tuple[str, ...]
    approved_query_realizations: tuple[str, ...]

    def approves_corpus(self, realization: str | None) -> bool:
        return realization in self.approved_corpus_realizations


@dataclass(frozen=True)
class ExecutionProfile:
    """One release-registered execution profile.

    ``mode`` is the operator-facing accelerator choice (``cpu`` | ``vulkan`` |
    ``cuda``) and keys the fixed runtime install plan; ``profile_id`` is the
    versioned registry identity recorded in persisted state and index
    metadata. The two are distinct so a future release can re-point a mode at
    a newly qualified profile (for example a complete CUDA embedder) without
    changing what existing installations recorded.
    """

    profile_id: str
    mode: str
    label: str
    placements: tuple[RolePlacement, ...]
    embedding_compatibility: EmbeddingCompatibilityContract
    supported_platforms: tuple[str, ...]
    supported_machines: tuple[str, ...]
    gpu_requirement: str | None  # None | 'vulkan' | 'nvidia' | 'apple'

    def placement(self, role: ModelRole) -> RolePlacement:
        for candidate in self.placements:
            if candidate.role is role:
                return candidate
        raise KeyError(f"profile {self.profile_id} has no placement for {role.value}")


@dataclass(frozen=True)
class HardwareSnapshot:
    """Deterministic inputs to profile resolution.

    ``machine`` is ``platform.machine()`` normalized to upper case. Vendor
    classification comes from the existing hardware probes' detail strings;
    ``None`` means no GPU was detected at all, ``"unknown"`` means a
    controller exists but its vendor could not be classified. ``gpu_driver``
    is the adapter's driver version, ``None`` when the probe could not read it.
    """

    platform: str
    machine: str
    gpu_detected: bool
    gpu_detail: str | None
    gpu_vendor: str | None
    gpu_driver: str | None = None


@dataclass(frozen=True)
class Resolution:
    """Outcome of profile resolution.

    ``needs_timing``: automatic acceleration chose a GPU route that Daecore has not yet timed
    against the CPU on this adapter, driver and runtime release.
    """

    profile: ExecutionProfile
    reason: str
    needs_timing: bool = False


class ProfileError(RuntimeError):
    """Base error for the execution-profile authority."""


class ProfileNotSupported(ProfileError):
    """An explicit override named a profile this machine cannot serve."""

    def __init__(self, mode: str, reason: str, supported_modes: tuple[str, ...]):
        self.mode = mode
        self.reason = reason
        self.supported_modes = supported_modes
        supported = ", ".join(supported_modes) or "cpu"
        super().__init__(
            f"accelerator mode {mode!r} is not supported on this machine "
            f"({reason}); supported modes here: {supported}"
        )


class ProfileStateError(ProfileError):
    """The persisted execution-profile record is missing or malformed.

    Raised only by strict readers (install/update repair paths). Serving
    paths use the fail-safe reader, which degrades to the CPU floor and
    surfaces this repair command instead of raising.
    """

    def __init__(self, detail: str, repair: str):
        self.detail = detail
        self.repair = repair
        super().__init__(f"{detail}; repair: {repair}")


# `--accelerator` is hidden from help, so the hint lists every accepted mode.
PROFILE_STATE_REPAIR = ACCELERATOR_REPAIR_COMMAND
PROFILE_STATE_DIAGNOSIS = "daecore doctor -v"


__all__ = [
    "PROFILE_STATE_REPAIR",
    "PROFILE_STATE_DIAGNOSIS",
    "EmbeddingCompatibilityContract",
    "ExecutionProfile",
    "HardwareSnapshot",
    "ModelRole",
    "ProfileError",
    "ProfileNotSupported",
    "ProfileStateError",
    "Resolution",
    "RolePlacement",
]
