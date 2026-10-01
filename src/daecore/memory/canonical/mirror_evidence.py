"""Fail-open, two-readable-epoch mirror-removal evidence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True)
class MirrorObservation:
    epoch_id: str
    observed_at: datetime
    readable: bool
    record_present: bool | None = None
    positive_record_removal: bool = False


@dataclass(frozen=True)
class MirrorPresenceState:
    disposition: str
    missing_readable_epochs: int
    last_missing_epoch_id: str | None
    last_missing_at: datetime | None
    transient_unavailable: bool = False


def observe_mirror_presence(
    prior: MirrorPresenceState | None,
    observation: MirrorObservation,
    *,
    minimum_epoch_separation: timedelta,
) -> MirrorPresenceState:
    """Advance deletion evidence; retries within one epoch never double-count."""

    if not observation.epoch_id.strip():
        raise ValueError("mirror reconciliation epoch id must not be empty")
    if minimum_epoch_separation.total_seconds() < 0:
        raise ValueError("mirror epoch separation must not be negative")
    missing_count = prior.missing_readable_epochs if prior else 0
    last_epoch = prior.last_missing_epoch_id if prior else None
    last_at = prior.last_missing_at if prior else None
    if observation.positive_record_removal:
        return MirrorPresenceState(
            "withdraw_positive_removal",
            max(1, missing_count),
            observation.epoch_id,
            observation.observed_at,
            False,
        )
    if not observation.readable or observation.record_present is None:
        return MirrorPresenceState(
            "retain_transient_unavailable",
            missing_count,
            last_epoch,
            last_at,
            True,
        )
    if observation.record_present:
        return MirrorPresenceState("retain_present", 0, None, None, False)
    if observation.epoch_id == last_epoch:
        return MirrorPresenceState(
            "retain_pending_confirmation", missing_count, last_epoch, last_at, False
        )
    if last_at is not None and observation.observed_at - last_at < minimum_epoch_separation:
        return MirrorPresenceState(
            "retain_pending_confirmation", missing_count, last_epoch, last_at, False
        )
    missing_count = min(2, missing_count + 1)
    return MirrorPresenceState(
        "withdraw_confirmed_missing" if missing_count >= 2 else "retain_pending_confirmation",
        missing_count,
        observation.epoch_id,
        observation.observed_at,
        False,
    )


__all__ = [
    "MirrorObservation",
    "MirrorPresenceState",
    "observe_mirror_presence",
]
