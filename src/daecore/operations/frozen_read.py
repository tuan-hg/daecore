"""Call eligibility and content time for a negotiated frozen update view.

This capability is narrower than an OperationContext: it grants no mutation
authority and opens no resources. The serving owner must bind its snapshot,
retain the security gates, and check eligibility at admission and publication.
Closure does not drain admitted work. The serving/fence owner must settle its
responses before releasing the snapshot or loading models.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime

from daecore.relay_support import protocol


class FrozenReadRefused(RuntimeError):
    """A call cannot use the frozen representation; no work was queued."""

    def __init__(self, retry_after_sec: int):
        self.error = protocol.update_window_refusal(retry_after_sec)
        super().__init__(self.error['message'])


@dataclass(frozen=True, eq=False)
class FrozenReadCapability:
    """One update's immutable identity and clock, with irreversible closure.

    Construction follows authenticated negotiation and capture by the fence;
    this object is not a replacement for that cross-process ownership proof.
    ``forget_at`` is the earliest pending forget in the captured schedule;
    None means the schedule was read successfully and has no pending deadline.
    Security/owner loss and the final switch call ``close`` independently of
    that deadline. The serving owner must arrange closure at forget time;
    ``read_time`` also checks it so delayed scheduling cannot publish an
    overdue answer.
    """

    operation_id: str
    snapshot_sha256: str
    frozen_at: datetime
    forget_at: datetime | None
    retry_after_sec: int
    _closed: threading.Event = field(default_factory=threading.Event, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.operation_id, str) or not self.operation_id.strip():
            raise ValueError('a frozen read requires its update operation identity')
        if not protocol.is_lower_hex(self.snapshot_sha256, 64):
            raise ValueError('a frozen read requires its captured snapshot identity')
        protocol.update_window_refusal(self.retry_after_sec)  # Validate the measured retry hint.
        for name in ('frozen_at', 'forget_at'):
            value = getattr(self, name)
            if value is None and name == 'forget_at':
                continue
            if not isinstance(value, datetime) or value.utcoffset() is None:
                raise ValueError(f'{name} must be an aware datetime')
            object.__setattr__(self, name, value.astimezone(UTC))

    @classmethod
    def negotiate(
        cls, peer_capabilities, *, operation_id: str, snapshot_sha256: str,
        frozen_at: datetime, forget_at: datetime | None, retry_after_sec: int | None,
    ) -> FrozenReadCapability | None:
        """Unsupported predecessors or absent measurements keep offline mode.

        The caller supplies the authenticated peer's advertised capabilities.
        Advertising support requires a frozen serving implementation and the
        fence's ownership handshake, not merely this protocol definition.
        """
        if not protocol.supports_update_window(peer_capabilities) or retry_after_sec is None:
            return None
        grant = cls(operation_id, snapshot_sha256, frozen_at, forget_at, retry_after_sec)
        if grant.forget_at is not None and grant.forget_at <= grant.frozen_at:
            return None
        return grant

    def close(self) -> None:
        """Revoke new reads and publication; later clock changes cannot reopen it."""
        self._closed.set()

    def read_time(self, tool: str, *, now: datetime) -> datetime:
        """Check one call boundary using live UTC, then return content's clock.

        Use the returned instant for lifecycle and relative-date answers only.
        Request deadlines, security checks and erasure always use live time.
        Holding this object does not authorize execution after it is closed.
        """
        if not isinstance(now, datetime) or now.utcoffset() is None:
            self.close()
            raise FrozenReadRefused(self.retry_after_sec)
        if now < self.frozen_at or (self.forget_at is not None and now >= self.forget_at):
            self.close()
        if (self._closed.is_set() or not isinstance(tool, str)
                or tool not in protocol.UPDATE_WINDOW_READ_TOOLS):
            raise FrozenReadRefused(self.retry_after_sec)
        return self.frozen_at


__all__ = ['FrozenReadCapability', 'FrozenReadRefused']
