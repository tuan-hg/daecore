"""Frozen input and output records shared by setup's ordered phases."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from daecore.relay_payload import RelayCommand

from .hosts import HOST_KEYS
from .merge.types import UNPLACED_ACTIONS, MergeAction
from .plan import HostPlan, PlanItem

# Hosts are selected by exact name, so the hint lists every accepted one.
HOST_SELECTION_HINT = f"daecore setup --host <{'|'.join(('detected', *HOST_KEYS))}> --yes"
# Full and focused setup both refuse to start while an uninstall is unfinished.
UNFINISHED_UNINSTALL = 'An earlier uninstall is not finished'



@dataclass(frozen=True)
class CliOptions:
    """Parsed CLI flags + derived choices."""

    hosts: tuple[str, ...]
    plan_file: Path | None
    yes: bool
    refresh_templates: bool
    check: bool
    interactive: bool
    prompt_on_tty: bool = False
    owned_only: bool = False



@dataclass(frozen=True)
class StableRelayPlan:
    """Read-only stable-relay action resolved before setup approval."""

    source: Path | None
    destination: Path
    needs_write: bool
    error: str | None = None
    payload: bytes | None = None
    destination_exists: bool | None = None
    destination_hash: str | None = None
    applicable: bool = True
    native_selection: RelayCommand | None = None



@dataclass(frozen=True)
class ResolvedSetupPlan:
    """Concrete setup actions frozen before any approval or mutation."""

    options: CliOptions
    host_plans: tuple[HostPlan, ...]
    relay: StableRelayPlan | None = None
    relay_dependent_items: tuple[tuple[HostPlan, PlanItem], ...] = ()
    has_actions: bool = False
    # Identity of the setup values used to render this exact plan.  The
    # success stamp records the plan, not a later reread of a concurrently
    # edited authority file.
    setup_hash: str | None = None
    advisories: tuple[str, ...] = ()

    @property
    def selected_hosts(self) -> tuple[str, ...]:
        return tuple(plan.host for plan in self.host_plans if plan.enabled and plan.host in HOST_KEYS)

    @property
    def write_count(self) -> int:
        return sum(
            1
            for host_plan in self.host_plans
            if host_plan.enabled
            for item in host_plan.items
            if item.merge_plan.is_writable
        )



def has_writes(plans: list[HostPlan], *, replaces_edits: bool = True) -> bool:
    """Whether applying ``plans`` would write a file. A file edited by hand is written only when the run
    ``replaces_edits`` (``--refresh-templates``); otherwise setup keeps it."""
    kept = (MergeAction.NOOP, *UNPLACED_ACTIONS, *(() if replaces_edits else (MergeAction.CUSTOMIZED,)))
    for hp in plans:
        if not hp.enabled:
            continue
        for item in hp.items:
            if item.merge_plan.action not in kept:
                return True
    return False
