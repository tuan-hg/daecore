"""The existing install intent and result types shared by its owners."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.health_readiness import HealthReadiness
from daecore.setup import SKIPPABLE_STEPS
from daecore.setup.bootstrap.words import Downloads

# How a blocked step's note begins when an earlier step did not finish. The
# receipt shows such steps on one row; any other blocked step keeps its reason.
BLOCKED_BY_PREREQUISITE = 'blocked by prerequisite'
BLOCKED_BY_READINESS = 'blocked by live readiness'


class SetupRefused(RuntimeError):
    """Why setup cannot plan this installation, as its one row says it: the problem, its cause and what clears it."""

    def __init__(self, problem: str, cause: str | None = None, *, fix: str | None = None, exit_code: int = 1):
        super().__init__(problem)
        self.problem, self.cause, self.fix, self.exit_code = problem, cause, fix, exit_code


class InstallPreparationError(RuntimeError):
    """A reported preflight refusal; no new install plan was approved."""

    def __init__(self, exit_code: int):
        super().__init__('install preparation was refused')
        self.exit_code = exit_code


class InstallBack(Exception):
    """Return to an earlier wizard page before any plan is approved."""


@dataclass(frozen=True)
class InstallCommands:
    """The operator commands install runs as steps, supplied by the command layer.

    Install prepares models, runs the first refresh and renders Doctor exactly
    as those commands do; the command layer owns them and hands them in.
    """

    prepare_models: Callable[..., Any]
    refresh: Callable[..., Any]


@dataclass(frozen=True)
class InstallOptions:
    """Resolved flags for one `daecore setup` run."""

    skip: frozenset[str]
    yes: bool
    refresh_templates: bool
    host: tuple[str, ...]
    commands: InstallCommands
    force_virtualized_fs: bool = False
    confirm_detected: bool = False
    plan_file: Path | None = None
    interactive_host_selection: bool = False

    def __post_init__(self) -> None:
        invalid = self.skip.difference(SKIPPABLE_STEPS)
        if invalid:
            raise ValueError('setup cannot skip: ' + ', '.join(sorted(invalid)))


@dataclass
class StepResult:
    """One node outcome: required state or a non-blocking ``advisory``. ``seconds`` is how long its work took."""

    name: str
    status: str
    rc: int = 0
    note: str = ''
    seconds: float | None = None


@dataclass(frozen=True)
class McpReadinessProbe:
    """Evidence collected through one real MCP client session."""

    initialized: bool = False
    tool_names: tuple[str, ...] = ()
    missing_tools: tuple[str, ...] = ()
    unexpected_tools: tuple[str, ...] = ()
    health_ok: bool = False
    health_text: str = ''
    readiness: HealthReadiness | None = None
    error: str | None = None

    @property
    def readiness_error(self) -> str | None:
        if self.readiness is None:
            return 'health did not provide a valid structured readiness block'
        if self.readiness.memory == 'locked':
            return (
                'health reports that the memory plane is locked; check the '
                'OS keychain, then run `daecore doctor`'
            )
        if not self.readiness.memory_usable:
            return (
                'health reports that the memory plane is unavailable; '
                'run `daecore doctor`'
            )
        return None

    @property
    def verified(self) -> bool:
        return (
            self.initialized
            and not self.missing_tools
            and not self.unexpected_tools
            and self.health_ok
            and self.readiness_error is None
            and self.error is None
        )


@dataclass(frozen=True)
class InstallReadiness:
    """Honest completion state for the one-shot install workflow.

    ``core_proven`` says the service, MCP and stored fingerprints passed their live checks, so the
    installation may start again later. Only readiness sets it, and only on a verified result that
    nothing but optional acceleration kept from finishing; every later failure builds a new state
    without it.
    """

    status: str
    verified: bool
    exit_code: int
    detail: str
    retry_command: str | None = None
    core_proven: bool = False


@dataclass(frozen=True)
class HostActivationReceipt:
    """Machine-safe activation facet for one selected setup host."""

    host: str
    activation: str
    evidence_class: str
    next_action: str

    def as_dict(self) -> dict[str, str]:
        """Return the stable data shape used by machine receipt renderers."""
        return {
            'host': self.host,
            'activation': self.activation,
            'evidence_class': self.evidence_class,
            'next_action': self.next_action,
        }


@dataclass(frozen=True)
class InstallResult:
    """Application evidence returned independently of its terminal rendering."""

    exit_code: int
    steps: tuple[StepResult, ...] = ()
    readiness: InstallReadiness | None = None
    host_activations: tuple[HostActivationReceipt, ...] = ()


@dataclass(frozen=True)
class PlanApplyOutcome:
    """Outcome of a non-step plan node applied before the main verb chain."""

    ok: bool
    detail: str = ''


@dataclass(frozen=True)
class NativeMemoryPlan:
    """Explicit native-memory source selection resolved before install approval."""

    discovered: tuple[Any, ...] = ()
    selected: tuple[Any, ...] = ()
    newly_selected: tuple[Any, ...] = ()
    # Workspace sources a person saw and left unticked: a no that must outlast this run.
    declined: tuple[Any, ...] = ()
    # New sources an unattended run left for a person to decide; the review says how to connect them.
    undecided: tuple[Any, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class FsRefusal:
    """Why Daecore's folder cannot hold its store: the problem, its reason and the fix."""

    problem: str
    reason: str
    fix: str | None = None


@dataclass(frozen=True)
class FsInstallPlan:
    """Filesystem safety verdict with an optional deferred acknowledgement."""

    finding: Any | None = None
    refusal: FsRefusal | None = None


@dataclass(frozen=True)
class AcceleratorInstallPlan:
    """The execution profile this installation will establish.

    New installations default to automatic acceleration, headless included:
    resolution picks the supported release profile for this machine and the
    models step prepares directly in the selected runtime when no workspace
    repair or selected import needs inference first. Otherwise the current
    profile supports that approved work before runtime replacement. The
    runtime change itself still runs through the one update-owned transition
    (candidate staged, provider-verified, models prepared, then activated),
    so a failed accelerated setup keeps the safe active profile and
    reports acceleration as UNFINISHED with one exact repair command instead
    of failing — or silently succeeding.

    ``action``: ``'activate'`` (an accelerated runtime must be built),
    ``'record'`` (the CPU floor, an explicit cpu choice, or a profile the
    current runtime already realizes — only the profile record is written),
    ``'unfinished'`` (automatic resolution could not be completed; the CPU
    floor is recorded with a repair), ``'refused'`` (an explicit
    override this machine cannot serve; install refuses at plan time).
    """

    action: str
    requested_mode: str = 'auto'
    requested_source: str = 'auto'
    profile_id: str | None = None
    mode: str | None = None
    label: str | None = None
    selection_reason: str = ''
    notice: str | None = None
    hardware: Any | None = None
    # The CPU floor, when ``profile_id`` is a GPU route setup still has to time: it may keep the CPU instead.
    alternate_profile_id: str | None = None
    # The runtime that serves now already holds this device's packages.
    installed: bool = False


@dataclass(frozen=True)
class RuntimeConfigPlan:
    """Frozen model/source configuration consumed by model preparation and refresh."""

    config: Any | None = None
    source_path: Path | None = None
    source_exists: bool = False
    source_hash: str | None = None
    authority_payload: bytes | None = None
    approved_postimage_hashes: tuple[str, ...] = ()
    refusal: str | None = None


@dataclass(frozen=True)
class RefreshInstallPlan:
    """Installation-wide repair bounded to the reviewed registry and source bytes."""

    runtime_config: RuntimeConfigPlan
    registry: Any
    workspace_configs: tuple[tuple[str, Any], ...] = ()
    frozen_inputs: Any | None = None
    action: str = 'refresh'
    detail: str = 'registered workspace indexes require repair'
    corpus_applicable: bool | None = None


@dataclass(frozen=True)
class InstallPlan:
    """Approved intent DAG for one install invocation.

    Concrete actions that depend on predecessor output may resolve later, but
    operator choices, host/scope ceilings, source selection, skip set, and
    required postconditions are frozen here.
    """

    options: InstallOptions
    fs: FsInstallPlan
    runtime_config: RuntimeConfigPlan
    accelerator: AcceleratorInstallPlan
    native_memory: NativeMemoryPlan
    orphan_manifest: dict | None
    setup: Any | None
    setup_hosts: tuple[str, ...]
    refresh: RefreshInstallPlan | None
    nodes: tuple[str, ...]
    dependencies: tuple[tuple[str, tuple[str, ...]], ...] = ()
    # Pre-apply host ownership evidence guides onboarding copy, not readiness.
    existing_setup: bool = False
    # An execution-profile record exists: the models passed their check on an earlier run.
    models_proven: bool = False
    # What the models need in memory beside what this device has; None when unknown or not applicable.
    model_memory: Any | None = None
    downloads: Downloads = Downloads()

    @property
    def shown_steps(self) -> tuple[str, ...]:
        """The steps a person sees. One that has nothing to do here is left out."""
        idle = {
            'setup': not self.setup_hosts,
            'refresh': self.refresh is not None and self.refresh.action == 'no-work',
            'native-memory': not self.native_memory.selected,
        }
        nodes = [node for node in self.nodes if not idle.get(node)]
        return (*nodes, 'acceleration')

    def close(self) -> None:
        """Release source copies after cancellation, failure, or consumption."""
        if self.refresh is not None and self.refresh.frozen_inputs is not None:
            self.refresh.frozen_inputs.cleanup()

    @property
    def dependency_map(self) -> dict[str, tuple[str, ...]]:
        """Return the frozen prerequisite edges for this approved intent."""
        return dict(self.dependencies)
