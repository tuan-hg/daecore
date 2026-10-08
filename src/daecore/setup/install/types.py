"""The existing install intent and result types shared by its owners."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.health_readiness import HealthReadiness

STEP_NAMES = ('models', 'setup', 'absorb', 'refresh', 'doctor')


class InstallPreparationError(RuntimeError):
    """A reported preflight refusal; no new install plan was approved."""

    def __init__(self, exit_code: int):
        super().__init__('install preparation was refused')
        self.exit_code = exit_code


@dataclass(frozen=True)
class InstallCommands:
    """The operator commands install runs as steps, supplied by the command layer.

    Install prepares models, runs the first refresh and renders Doctor exactly
    as those commands do; the command layer owns them and hands them in.
    """

    prepare_models: Callable[..., Any]
    refresh: Callable[..., Any]
    doctor: Callable[..., Any]


@dataclass(frozen=True)
class InstallOptions:
    """Resolved flags for one `daecore install` run."""

    skip: frozenset[str]
    yes: bool
    refresh_templates: bool
    project_root: Path
    host: tuple[str, ...]
    commands: InstallCommands
    allow_editable_runtime: bool = False
    force_virtualized_fs: bool = False
    confirm_detected: bool = False
    plan_file: Path | None = None
    interactive_host_selection: bool = False
    accelerator: str = 'auto'


@dataclass
class StepResult:
    """One node outcome: required state or a non-blocking ``advisory``."""

    name: str
    status: str
    rc: int = 0
    note: str = ''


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
    """Honest completion state for the one-shot install workflow."""

    status: str
    verified: bool
    exit_code: int
    detail: str
    retry_command: str | None = None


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
    error: str | None = None


@dataclass(frozen=True)
class FsInstallPlan:
    """Filesystem safety verdict with an optional deferred acknowledgement."""

    finding: Any | None = None
    refusal: str | None = None


@dataclass(frozen=True)
class AcceleratorInstallPlan:
    """The execution profile this installation will establish.

    New installations default to automatic acceleration, headless included:
    resolution picks the supported release profile for this machine and the
    models step prepares the safe current profile; any runtime replacement
    runs after the approved base work and before readiness. The
    runtime change itself still runs through the one update-owned transition
    (candidate staged, provider-verified, models prepared, then activated),
    so a failed accelerated setup keeps the safe active profile and
    reports acceleration as UNFINISHED with one exact repair command instead
    of failing — or silently succeeding.

    ``action``: ``'activate'`` (an accelerated runtime must be built),
    ``'record'`` (the CPU floor, an explicit cpu choice, or a profile the
    current runtime already realizes — only the profile record is written),
    ``'unfinished'`` (automatic resolution could not be completed; the CPU
    floor is recorded with a repair),
    ``'skip'`` (the models step was skipped), ``'refused'`` (an explicit
    override this machine cannot serve; install refuses at plan time).
    """

    action: str = 'skip'
    requested_mode: str = 'auto'
    requested_source: str = 'auto'
    profile_id: str | None = None
    mode: str | None = None
    label: str | None = None
    selection_reason: str = ''
    notice: str | None = None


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
class WorkspaceIntakePlan:
    """Read-only workspace registration decision bounded to one root."""

    status: str
    root: Path
    detail: str
    entry: Any | None = None
    registry: Any | None = None
    declared_config: Any | None = None
    ignore_patterns: tuple[str, ...] = ()
    config_path: Path | None = None
    config_exists: bool = False
    config_hash: str | None = None
    ignore_path: Path | None = None
    ignore_exists: bool = False
    ignore_hash: str | None = None
    authority_existed: bool | None = None
    authority_hash: str | None = None
    intake_authority_existed: bool | None = None
    intake_authority_hash: str | None = None
    projected_authority_payload: bytes | None = None
    indexable: bool | None = None


@dataclass(frozen=True)
class RefreshInstallPlan:
    """Approved single-workspace refresh blast-radius ceiling.

    ``workspace_id`` is None when the refresh leg has no populated corpus to
    build (intake was skipped, declined, or registered an empty workspace).
    It is never an empty string: a falsey id that still compares as an identity
    is how a guard silently stops guarding.
    """

    root: Path
    workspace_id: str | None
    runtime_config: RuntimeConfigPlan
    registry: Any | None = None
    workspace_configs: tuple[tuple[str, Any], ...] = ()
    frozen_inputs: Any | None = None
    build_mode: str = 'scoped'
    action: str = 'refresh'
    detail: str = 'workspace index requires refresh'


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
    workspace_intake: WorkspaceIntakePlan
    refresh: RefreshInstallPlan | None
    nodes: tuple[str, ...]
    dependencies: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def close(self) -> None:
        """Release source copies after cancellation, failure, or consumption."""
        if self.refresh is not None and self.refresh.frozen_inputs is not None:
            self.refresh.frozen_inputs.cleanup()

    @property
    def dependency_map(self) -> dict[str, tuple[str, ...]]:
        """Return the frozen prerequisite edges for this approved intent."""
        return dict(self.dependencies)
