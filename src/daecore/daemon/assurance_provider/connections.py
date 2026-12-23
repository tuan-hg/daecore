"""Whether agent connections that dropped came back, from the connection log."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from daecore.assurance.contracts import HealthContract
from daecore.assurance.events import validate_opaque_ref
from daecore.assurance.providers import ObservationVerdict, ProviderResult
from daecore.daemon.assurance_provider.check import Check
from daecore.observability.rotate import decode_line, read_rotated_lines
from daecore.time_utils import parse_time, utc_now

_EVENT_LOG = "mcp_events.jsonl"
_EVENT_TAIL_LIMIT = 4_096
_BASE_FIELDS = frozenset({"timestamp", "kind", "level", "correlation_id"})
# Each kind of connection event with the fields it may add to the base ones.
_KINDS = {
    "mcp_continuity.detached": frozenset(),
    "mcp_continuity.outage": frozenset({"reason"}),
    "mcp_continuity.planned": frozenset({"reason", "maintenance_correlation_id"}),
    "mcp_continuity.recovered": frozenset(),
}


class ContinuityEvidenceError(ValueError):
    """The saved connection log cannot support a health claim."""


def _identity(value: object, field_name: str) -> str:
    try:
        return validate_opaque_ref(value, field=field_name)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ContinuityEvidenceError(f"{field_name} is invalid") from exc


@dataclass(slots=True)
class _Episodes:
    """Each dropped connection by its correlation id, and how it ended."""

    detached: int = 0
    closes: int = 0
    # Each planned drop with the maintenance that caused it.
    planned: dict[str, str] = field(default_factory=dict)
    outages: set[str] = field(default_factory=set)
    recovered: set[str] = field(default_factory=set)
    abandoned: set[str] = field(default_factory=set)

    def add(self, row: Mapping[str, Any]) -> None:
        kind = row.get("kind")
        if kind not in _KINDS:
            return
        if parse_time(row.get("timestamp")) is None or row.get("level") != "info":
            raise ContinuityEvidenceError("continuity source has an invalid event base")
        if set(row) - _BASE_FIELDS - _KINDS[kind]:
            raise ContinuityEvidenceError("continuity event contains undeclared evidence")
        if kind == "mcp_continuity.detached":
            self._detach(row.get("correlation_id"))
            return
        episode = _identity(row.get("correlation_id"), "continuity correlation")
        if kind == "mcp_continuity.recovered":
            self.recovered.add(episode)
        else:
            self._close(episode, row, planned=kind == "mcp_continuity.planned")

    def _detach(self, correlation: object) -> None:
        self.detached += 1
        if correlation is not None:
            self.abandoned.add(_identity(correlation, "continuity correlation"))

    def _close(self, episode: str, row: Mapping[str, Any], *, planned: bool) -> None:
        reason = row.get("reason")
        if not isinstance(reason, str) or not reason:
            raise ContinuityEvidenceError("continuity close is missing its reason")
        self.closes += 1
        maintenance = _identity(row.get("maintenance_correlation_id"), "maintenance correlation") if planned else None
        if episode in (self.outages if planned else self.planned):
            raise ContinuityEvidenceError("continuity episode changed classification")
        if maintenance is None:
            self.outages.add(episode)
        elif self.planned.setdefault(episode, maintenance) != maintenance:
            raise ContinuityEvidenceError("planned episode changed maintenance identity")

    def counts(self) -> dict[str, int]:
        episodes = set(self.planned) | self.outages
        recovered, abandoned = self.recovered & episodes, self.abandoned & episodes
        return {
            "abandoned_episodes": len(abandoned),
            "continuity_events": self.detached + self.closes + len(self.recovered),
            "detached_sessions": self.detached,
            "orphan_recoveries": len(self.recovered - episodes),
            "outage_episodes": len(self.outages),
            "pending_episodes": len(episodes - recovered - abandoned),
            "planned_episodes": len(self.planned),
            "raw_close_events": self.closes,
            "recovered_episodes": len(recovered),
        }


def _summarize(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    episodes = _Episodes()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ContinuityEvidenceError("continuity source row must be a mapping")
        episodes.add(row)
    return episodes.counts()


class McpContinuityProvider(Check):
    """Agent connections, counted without their content. A drop not yet recovered passes with its own reason:
    it is measured, and no policy enforces it until its false positives are reviewed."""

    provider_id = "background.mcp-continuity.provider"
    provider_version = "1"

    def __init__(self, home: Path, *, event_source: Callable[[], Iterable[Mapping[str, Any]]] | None = None,
                 clock=utc_now) -> None:
        super().__init__(clock=clock)
        self._home = Path(home)
        self._event_source = event_source or self._read_events

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_own(health)
        try:
            counts = _summarize(tuple(self._event_source()))
        except ContinuityEvidenceError:
            return self._result(ObservationVerdict.FAIL, "continuity_evidence_invalid", {"invalid_records": 1})
        except (OSError, TimeoutError, UnicodeError):
            return self._result(ObservationVerdict.FAIL, "continuity_evidence_unavailable", {"unavailable_sources": 1})
        reason = ("continuity_shadow_pending" if counts["pending_episodes"]
                  else "continuity_correlated" if counts["continuity_events"] else "continuity_idle")
        return self._result(ObservationVerdict.PASS, reason, counts)

    def _read_events(self) -> tuple[Mapping[str, Any], ...]:
        rows: list[Mapping[str, Any]] = []
        for _path, _line_number, line in read_rotated_lines(
                self._home / _EVENT_LOG, tail=_EVENT_TAIL_LIMIT, errors="strict"):
            try:
                row = decode_line(line)
            except ValueError as exc:
                raise ContinuityEvidenceError("continuity log contains invalid JSON") from exc
            if not isinstance(row, dict):
                raise ContinuityEvidenceError("continuity log row must be an object")
            rows.append(row)
        return tuple(rows)


__all__ = ["ContinuityEvidenceError", "McpContinuityProvider"]
