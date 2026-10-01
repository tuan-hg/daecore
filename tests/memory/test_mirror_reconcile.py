from __future__ import annotations

from datetime import UTC, datetime, timedelta

from daecore.memory.canonical.mirror_evidence import MirrorObservation, observe_mirror_presence


def test_mirror_delete_requires_positive_removal_or_two_readable_epochs() -> None:
    now = datetime(2026, 7, 22, tzinfo=UTC)
    first = observe_mirror_presence(
        None,
        MirrorObservation("epoch-1", now, readable=True, record_present=False),
        minimum_epoch_separation=timedelta(seconds=30),
    )
    assert first.disposition == "retain_pending_confirmation"
    assert first.missing_readable_epochs == 1

    retry = observe_mirror_presence(
        first,
        MirrorObservation(
            "epoch-1",
            now + timedelta(seconds=60),
            readable=True,
            record_present=False,
        ),
        minimum_epoch_separation=timedelta(seconds=30),
    )
    assert retry.missing_readable_epochs == 1
    assert retry.disposition == "retain_pending_confirmation"

    unavailable = observe_mirror_presence(
        retry,
        MirrorObservation("epoch-2", now + timedelta(seconds=90), readable=False),
        minimum_epoch_separation=timedelta(seconds=30),
    )
    assert unavailable.disposition == "retain_transient_unavailable"
    assert unavailable.missing_readable_epochs == 1
    assert unavailable.transient_unavailable is True

    second = observe_mirror_presence(
        unavailable,
        MirrorObservation(
            "epoch-3",
            now + timedelta(seconds=120),
            readable=True,
            record_present=False,
        ),
        minimum_epoch_separation=timedelta(seconds=30),
    )
    assert second.disposition == "withdraw_confirmed_missing"
    assert second.missing_readable_epochs == 2

    immediate = observe_mirror_presence(
        None,
        MirrorObservation(
            "epoch-x",
            now,
            readable=True,
            record_present=False,
            positive_record_removal=True,
        ),
        minimum_epoch_separation=timedelta(seconds=30),
    )
    assert immediate.disposition == "withdraw_positive_removal"


def test_present_record_resets_missing_evidence() -> None:
    now = datetime(2026, 7, 22, tzinfo=UTC)
    missing = observe_mirror_presence(
        None,
        MirrorObservation("one", now, readable=True, record_present=False),
        minimum_epoch_separation=timedelta(seconds=1),
    )
    present = observe_mirror_presence(
        missing,
        MirrorObservation(
            "two",
            now + timedelta(seconds=2),
            readable=True,
            record_present=True,
        ),
        minimum_epoch_separation=timedelta(seconds=1),
    )
    assert present.disposition == "retain_present"
    assert present.missing_readable_epochs == 0
    assert present.transient_unavailable is False
