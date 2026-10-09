"""A frozen update grant carries read eligibility, never mutation authority."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta, timezone

import pytest

from daecore.operations.frozen_read import FrozenReadCapability, FrozenReadRefused
from daecore.relay_support import protocol

START = datetime(2026, 10, 9, 12, tzinfo=UTC)


def capability(**changes):
    fields = dict(operation_id='update-test', snapshot_sha256='a' * 64,
                  frozen_at=START, forget_at=START + timedelta(minutes=5), retry_after_sec=123)
    fields.update(changes)
    return FrozenReadCapability.negotiate(
        {protocol.UPDATE_WINDOW_CAPABILITY: protocol.UPDATE_WINDOW_VERSION}, **fields,
    )


def test_only_frozen_content_tools_receive_the_snapshot_clock():
    from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

    expected = {'recall', 'browse', 'inspect', 'timeline', 'health'}
    assert protocol.UPDATE_WINDOW_READ_TOOLS == expected
    grant = capability()
    for name in expected:
        assert grant.read_time(name, now=START + timedelta(minutes=1)) == START
    for name in set(MCP_ENTRYPOINT_OPERATION_TYPES) - expected | {'future_tool', 'fetch_stats'}:
        with pytest.raises(FrozenReadRefused) as caught:
            grant.read_time(name, now=START)
        assert caught.value.error == protocol.update_window_refusal(123)
    # A refused write does not invalidate unrelated permitted readers.
    assert grant.read_time('recall', now=START) == START


def test_content_clock_is_immutable_utc_and_independent_of_live_time():
    local = START.astimezone(timezone(timedelta(hours=-5)))
    grant = capability(frozen_at=local, forget_at=None)
    for elapsed in (0, 60, 86400):
        content_time = grant.read_time('timeline', now=START + timedelta(seconds=elapsed))
        assert content_time == START and content_time.tzinfo is UTC
        # Relative windows and lifecycle cutoffs derive from this same instant.
        assert content_time - timedelta(days=7) == datetime(2026, 10, 2, 12, tzinfo=UTC)
        assert content_time < START + timedelta(seconds=30)
    with pytest.raises(FrozenInstanceError):
        grant.frozen_at = START + timedelta(seconds=1)


def test_a_due_forget_revokes_at_the_exact_boundary_even_after_clock_rollback():
    due = START + timedelta(seconds=10)
    grant = capability(forget_at=due)
    assert grant.read_time('inspect', now=due - timedelta(microseconds=1)) == START
    with pytest.raises(FrozenReadRefused):
        grant.read_time('inspect', now=due)
    with pytest.raises(FrozenReadRefused):
        grant.read_time('inspect', now=START)


def test_revocation_between_admission_and_publication_refuses_the_result():
    grant = capability()
    assert grant.read_time('browse', now=START) == START
    grant.close()
    grant.close()
    with pytest.raises(FrozenReadRefused):
        grant.read_time('browse', now=START)


@pytest.mark.parametrize('now', [None, START.replace(tzinfo=None), START - timedelta(seconds=1)])
def test_an_unusable_live_clock_closes_the_grant(now):
    grant = capability()
    with pytest.raises(FrozenReadRefused):
        grant.read_time('health', now=now)
    with pytest.raises(FrozenReadRefused):
        grant.read_time('health', now=START)


@pytest.mark.parametrize('peer', [None, {}, [], True, {'update_frozen_reads': True},
                                 {'update_frozen_reads': '1'}, {'update_frozen_reads': 2}])
def test_an_older_or_unknown_handshake_retains_offline_mode(peer):
    assert FrozenReadCapability.negotiate(
        peer, operation_id='update-test', snapshot_sha256='a' * 64,
        frozen_at=START, forget_at=None, retry_after_sec=123,
    ) is None


def test_missing_measurement_retains_offline_mode():
    assert capability(retry_after_sec=None) is None


@pytest.mark.parametrize('due', [START, START - timedelta(seconds=1)])
def test_an_already_due_forget_cannot_open_a_window(due):
    assert capability(forget_at=due) is None


@pytest.mark.parametrize('changes', [
    {'operation_id': ''}, {'snapshot_sha256': 'unbound'}, {'retry_after_sec': True},
    {'retry_after_sec': 0}, {'frozen_at': START.replace(tzinfo=None)},
    {'forget_at': START.replace(tzinfo=None)},
])
def test_a_malformed_snapshot_grant_is_not_constructed(changes):
    with pytest.raises(ValueError):
        capability(**changes)


def test_read_eligibility_never_grants_canonical_mutation_authority():
    from daecore.operations.context import current_operation_context, require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.errors import OperationAuthorityError

    assert current_operation_context() is None
    assert capability().read_time('recall', now=START) == START
    with pytest.raises(OperationAuthorityError):
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)


@pytest.mark.parametrize('tool', [None, [], {}, 1, 'Recall', ' recall'])
def test_unrecognized_tool_shapes_cannot_borrow_the_grant(tool):
    with pytest.raises(FrozenReadRefused):
        capability().read_time(tool, now=START)
