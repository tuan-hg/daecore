"""Typed synchronization outcomes independent of any user interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from daecore.memory.native_folders import leaving_note


@dataclass(frozen=True)
class LaneResult:
    lane_id: str
    family: str
    source_ref: str | None
    ok: bool
    detail: str
    repair: str | None = None
    next_action: str | None = None
    applicable: bool = True
    # Items left out without failing the lane, each named for the operator.
    warnings: tuple[str, ...] = ()
    # Folders counting down to leaving, as (path, epoch leaves_at): --json words them with the
    # exact time and a screen as people read dates, after the other warnings.
    leaving: tuple[tuple[str, float], ...] = ()


@dataclass
class SyncResult:
    """Shared verdict for every public sync mode."""

    mode: str
    ok: bool
    exit_code: int
    summary: str
    policy_automatic: bool | None = None
    policy_source: str | None = None
    daemon_alive: bool | None = None
    watcher: dict[str, Any] | None = None
    source_state_error: str | None = None
    lanes: list[LaneResult] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    pending_unknown: bool = False
    repair: str | None = None
    error: str | None = None
    dry_run: bool = False
    # What stayed unchanged when approval was declined; human output only.
    declined: str | None = None
    # The screen's verdict and the sentence beneath it, when they differ from the machine summary; human output
    # only. With a title, a failure's error shows once on its own row above it, named by ``problem`` or else by
    # the summary.
    title: str | None = None
    note: str | None = None
    problem: str | None = None

    def __post_init__(self) -> None:
        if self.ok != (self.exit_code == 0):
            raise ValueError('sync result success must agree with its exit code')

    def payload(self) -> dict[str, Any]:
        return {
            'mode': self.mode,
            'summary': self.summary,
            'policy_automatic': self.policy_automatic,
            'policy_source': self.policy_source,
            'daemon_alive': self.daemon_alive,
            'watcher': self.watcher,
            'source_state_error': self.source_state_error,
            'pending_unknown': self.pending_unknown,
            'repair': self.repair,
            'dry_run': self.dry_run,
            'lanes': [
                {
                    'lane_id': lane.lane_id,
                    'family': lane.family,
                    'source_ref': lane.source_ref,
                    'ok': lane.ok,
                    'detail': lane.detail,
                    'repair': lane.repair,
                    'next_action': lane.next_action,
                    'applicable': lane.applicable,
                    'warnings': [*lane.warnings, *(leaving_note(path, at, exact=True) for path, at in lane.leaving)],
                }
                for lane in self.lanes
            ],
            'sources': list(self.sources),
        }


__all__ = [
    'LaneResult',
    'SyncResult',
]
