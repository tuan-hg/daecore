"""Cancellation authority survives privacy minimization and older transfers."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureTarget
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.cancellation import Cancellation
from daecore.memory.records.correction_history.occurrences import read_occurrence
from tests._helpers.erasure import seal_erasure
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
_AT = datetime(2026, 10, 26, 12, tzinfo=UTC)
_KEY = b'k' * 32


def _decision(store, *, created=True):
    target = store.remember('The original retained claim.', now=_AT).record
    winner = None
    if created:
        winner = store.remember('The accidental replacement.', _pending_winner_for=target.id, now=_AT).record
    result = supersede_record(
        store, target.id, CorrectionRequest(
            reason='An original correction reason is not a cancellation descriptor.', now=_AT,
            expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=created),
        ), replacement=Replacement(winner, created=created, activate=created) if winner is not None else None,
    )
    occurrence = read_occurrence(store.database.correction_events(result['correction_id']))
    decision = Cancellation.capture(occurrence, canceled_at=_AT + timedelta(seconds=1))
    return target, winner, decision


@pytest.mark.parametrize('created', [False, True])
def test_durable_intent_carries_inverse_without_body_or_reason_and_without_identity_suppression(store, tmp_path, created):
    target, winner, decision = _decision(store, created=created)
    home = tmp_path / 'authority'
    with ErasureAuthority.open(home, master_key=_KEY, create=True) as authority:
        assert authority.begin_cancellation(decision) == 1
        assert authority.pending_cancellations() == (decision.correction_id,)
    with ErasureAuthority.open(home, master_key=_KEY) as authority:
        saved = authority.exclusions()
        descriptor = saved.cancellations[decision.correction_id]
        assert descriptor.commitment == decision.commitment
        assert descriptor.snapshot(descriptor.targets[0])['incarnation_id'] == target.incarnation_id
        assert len(saved.proofs) == int(created)
        assert not saved.matching(target.id, target.incarnation_id)
        if winner is not None:
            assert saved.matching(winner.id, winner.incarnation_id)
            assert not saved.matching(winner.id, 'f' * 64)
            assert not saved.matching(winner.id)
            assert all(ref.record_id != winner.id for ref in descriptor.references)
        serialized = str(descriptor.to_dict())
        assert target.content not in serialized
        assert 'original correction reason' not in serialized
        authority.complete_cancellation(decision.correction_id, at=_AT + timedelta(seconds=2))
        assert authority.pending_cancellations() == ()
        assert authority.generation() == 1


def test_later_forget_minimizes_participant_and_an_old_transfer_cannot_refill_it(store, tmp_path):
    target, _winner, decision = _decision(store)
    with ErasureAuthority.open(tmp_path / 'authority', master_key=_KEY, create=True) as authority:
        authority.begin_cancellation(decision)
        prior = authority.exclusions()
        seal_erasure(authority, [ErasureTarget(target.id, target.incarnation_id)],
                     request_id='fg_' + '1' * 32, at=_AT + timedelta(seconds=3))
        minimized = authority.exclusions()
        saved = minimized.cancellations[decision.correction_id]
        assert saved.commitment == decision.commitment
        assert all(ref.record_id is None for ref in saved.references)
        assert all(item.before is None for item in saved.participants)
        assert target.id not in str(saved.to_dict())
        assert authority.import_exclusions(prior) == 2
        assert authority.exclusions().cancellations == minimized.cancellations
        assert prior.union(minimized).cancellations == minimized.cancellations


def test_disagreeing_inverse_refuses_before_authority_changes(store, tmp_path):
    _target, _winner, decision = _decision(store)
    with ErasureAuthority.open(tmp_path / 'authority', master_key=_KEY, create=True) as authority:
        authority.begin_cancellation(decision)
        before = authority.exclusions()
        conflicting = replace(decision, original_at='2026-10-26T11:59:59Z')
        with pytest.raises(ValueError, match='conflicting immutable'):
            before.cancellations[decision.correction_id].union(conflicting)
        assert authority.generation() == 1
        assert authority.exclusions().inventory() == before.inventory()


def test_independent_undos_agree_without_discarding_either_audit_or_selecting_a_device_clock(store, tmp_path):
    _target, _winner, first = _decision(store)
    occurrence = read_occurrence(store.database.correction_events(first.correction_id))
    second = Cancellation.capture(occurrence, canceled_at=_AT + timedelta(seconds=5),
                                  actor=('another-agent', 'model-b', 'session-b'), retry_digest='a' * 64)
    with ErasureAuthority.open(tmp_path / 'first', master_key=_KEY, create=True) as left:
        left.begin_cancellation(first)
        left.complete_cancellation(first.correction_id, at=_AT + timedelta(seconds=2))
        original = left.exclusions()
        with ErasureAuthority.open(tmp_path / 'second', master_key=b'z' * 32, create=True) as right:
            right.begin_cancellation(second)
            incoming = right.exclusions()
        assert left.import_exclusions(incoming) == 2
        merged = left.exclusions()
        combined = merged.cancellations[first.correction_id]
        assert combined.commitment == first.commitment == second.commitment
        assert set(combined.audits) == {*first.audits, *second.audits}
        assert len(merged.proofs) == 1
        assert original.union(incoming).cancellations == incoming.union(original).cancellations
        assert left.import_exclusions(original) == 2
        assert left.exclusions().cancellations == merged.cancellations


def test_reading_a_cancellation_cannot_change_its_sealed_proof(store):
    _target, _winner, decision = _decision(store)
    encoded = decision.to_dict()
    participant = decision.targets[0]
    expected = decision.snapshot(participant)

    references = decision.reference_map
    references.clear()
    snapshot = decision.snapshot(participant)
    snapshot['incarnation_id'] = 'f' * 64
    snapshot['authors'].clear()

    assert decision.snapshot(participant) == expected
    assert decision.to_dict() == encoded
    assert Cancellation.from_dict(encoded).commitment == decision.commitment
