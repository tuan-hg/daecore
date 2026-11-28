"""Build facts and publication outcomes shared by index writers and their callers."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from daecore.retrieval.build.memory import MemoryProjectionMetrics


def chunk_counts(conn) -> dict:
    """The index total includes memory. Per-workspace counts describe documents only."""
    from daecore.storage.index import profiles

    return {
        'chunk_count': profiles.get_chunk_count(conn),
        'workspace_chunks': profiles.get_workspace_chunk_counts(conn),
    }


def build_result(conn, *, embedded: int, cached: int, memory: MemoryProjectionMetrics | None = None, **facts) -> dict:
    result = {**chunk_counts(conn), 'embedded': embedded, 'cached': cached, **facts}
    if memory is not None:
        result.update(memory_rows=memory.projected, memory_projection_degraded=memory.degraded,
                      memory_projection_error_type=memory.error_type)
    return result


def publication_result(
    build: Mapping | None = None, *, mode: str | None = None, skipped: Sequence[str] | None = None,
    unavailable_workspaces: Mapping[str, str] | None = None, publication_incomplete: str | None = None,
    generation: int | None = None, owed: Sequence[str] = (), dropped: Sequence[str] = (),
    serving_incomplete: bool = False,
) -> dict:
    """Attach the publication facts to the build that supplied its counts.

    A switch can report its own receipt without build facts. Its generation, owed sweeps and authorized drops
    belong together. A withheld switch carries its reason without claiming a generation or counts of its own.
    """
    result = dict(build) if build is not None else {}
    if 'unavailable_workspaces' not in result and (outcomes := result.get('outcomes')) is not None:
        # A copied workspace can still have passages even though this build could not refresh it.
        if skipped is None:
            skipped = [key for key, state in outcomes.items() if state == 'root unlisted']
        unavailable_workspaces = {
            **{key: state for key, state in outcomes.items() if state in {'unavailable', 'root unlisted'}},
            **(unavailable_workspaces or {}),
        }
    if mode is not None:
        result['mode'] = mode
    if skipped is not None:
        result['skipped'] = skipped
    if unavailable_workspaces is not None:
        result['unavailable_workspaces'] = dict(unavailable_workspaces)
    if publication_incomplete is not None:
        result['publication_incomplete'] = publication_incomplete
        if serving_incomplete:
            result['serving_incomplete'] = True
    if generation is not None:
        result.update(generation=generation, owed=list(owed), dropped=list(dropped))
    return result


@dataclass(frozen=True)
class PublicationCompletion:
    """The result of finishing the already-served generation's durable handoff."""

    reason: str | None = None

    @property
    def complete(self) -> bool:
        return self.reason is None

    @property
    def summary(self) -> str:
        return self.reason or 'verified and completed the served generation'


@dataclass(frozen=True)
class PublicationStatus:
    """Reasons a caller may have more work after a build returns."""

    incomplete: str | None
    unavailable: Mapping[str, str]
    memory_degraded: bool
    corpus_pending: bool
    serving_incomplete: bool = False

    @classmethod
    def from_result(cls, result: Mapping) -> PublicationStatus:
        return cls(result.get('publication_incomplete'), result.get('unavailable_workspaces') or {},
                   bool(result.get('memory_projection_degraded')), result.get('corpus_pending', False),
                   bool(result.get('serving_incomplete')))

    @property
    def pending_corpus_reason(self):
        return self.incomplete or self.corpus_pending or self.unavailable
