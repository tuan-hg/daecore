"""One health reply while it is built: its blocks, the problems found and the index they were read from."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from daecore.server.health_report.problems import problem_notice, refusal_notice


# The reply shows only what can change what its reader does next. A duration is in whole milliseconds and is
# left out when it rounds to 0 ms. A problem count appears only when it is nonzero, and a count that could not
# be read stays null. Totals, such as current memories, always appear, because a zero there is a diagnosis.
def nonzero(counts: dict, keys) -> dict:
    return {key: counts[key] for key in keys if key in counts and counts[key] != 0}


@dataclass(slots=True)
class Report:
    packet: dict[str, Any]
    notices: list[dict] = field(default_factory=list)
    # The index profile read, or None when nothing could read one.
    profile: Any = None

    @property
    def readiness(self) -> dict[str, str]:
        return self.packet['readiness']

    @property
    def index_path(self):
        """The served index generation, or None without one that can be read."""
        readable = self.profile is not None and self.profile.exists and self.readiness['index'] != 'unavailable'
        return self.profile.resolved_index_path if readable else None

    def problem(self, code: str, **facts) -> None:
        self.notices.append(problem_notice(code, **facts))

    def refused(self, refusal) -> None:
        self.notices.append(refusal_notice(refusal))


__all__ = ['Report', 'nonzero']
