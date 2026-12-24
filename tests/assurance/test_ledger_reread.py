"""A ledger proved once can be proved again without decoding events whose stored bytes have not changed.

The quick read must judge every stored value as a complete read does, so each case runs both.
"""
from __future__ import annotations

import pytest

from daecore.assurance import events
from daecore.assurance.events import AssuranceEventType
from daecore.assurance.ledger import LedgerIntegrityError
from tests._helpers.raw_assurance import rechain

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

# One event the complete read proved, and one added since.
PROVED, ADDED = 2, 5
CHANGED = {
    'sequence': '99', 'event_id': "'AE-other'", 'schema_version': '2', 'event_type': "'monitor.unknown'",
    'timestamp': "'2026-08-14T09:00:00Z'", 'correlation_id': "'other'", 'scope_ref': "'other'", 'payload': "'{}'",
    'prev_hash': f"'{'9' * 64}'", 'event_hash': f"'{'9' * 64}'",
}
EDITS = [
    *(f'UPDATE assurance_ledger SET {column}={value} WHERE sequence={sequence}'
      for sequence in (PROVED, ADDED) for column, value in CHANGED.items()),
    *(f'DELETE FROM assurance_ledger WHERE sequence={sequence}' for sequence in (PROVED, ADDED, 6)),
    'DELETE FROM assurance_ledger',
    "UPDATE daecore_meta SET value='5' WHERE key='assurance_ledger_head_sequence'",
    "DELETE FROM daecore_meta WHERE key='assurance_ledger_head_hash'",
    "UPDATE assurance_heartbeat_journal SET payload='{}'",
    'DELETE FROM assurance_heartbeat_journal',
]
# A complete read accepts the same facts in other bytes, so the quick one must too.
SAME_FACTS = [
    f'UPDATE assurance_ledger SET payload={value} WHERE sequence={sequence}'
    for sequence in (PROVED, ADDED) for value in ("payload||' '", 'CAST(payload AS BLOB)')
]


def _decision(ledger, number):
    ledger.append(AssuranceEventType.DECISION_COMMITTED, {'decision_kind': f'decision.{number}', 'outcome': 'accepted'},
                  correlation_id=f'co-{number}')


@pytest.fixture
def store(tmp_path):
    from daecore.storage.meta_store import open_meta_store

    opened = open_meta_store(tmp_path, b'a' * 32)
    yield opened
    opened.close()


@pytest.fixture
def ledger(store):
    """Four events and an open journal, proved whole, then two events added."""
    opened = store.assurance_ledger()
    facts = {'health_id': 'test.health', 'provider_id': 'test.provider', 'provider_version': '1', 'verdict': 'pass',
             'evidence_digest': 'e' * 64, 'counts': {'issues': 0}}
    opened.append(AssuranceEventType.OBSERVATION_RECORDED, facts, correlation_id='co-1')
    for number in (2, 3, 4):
        _decision(opened, number)
    opened.record_heartbeat(facts)
    opened.verify_integrity()
    for number in (5, 6):
        _decision(opened, number)
    return opened


def _outcome(read):
    try:
        return read()
    except LedgerIntegrityError as refused:
        return str(refused)


def _decoded(monkeypatch, read):
    """What ``read`` returns, and which decisions it decoded on the way."""
    validate, seen = events.validate_event_payload, []

    def counted(kind, payload, **kwargs):
        if 'decision_kind' in payload:
            seen.append(payload['decision_kind'])
        return validate(kind, payload, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(events, 'validate_event_payload', counted)
        return read(), seen


@pytest.mark.parametrize('read', ['reverify_integrity', 'verified_event_hashes'])
def test_a_quick_read_judges_every_change_as_a_complete_read_does(store, ledger, read):
    connection = store._connection()
    accepted = []
    for edit in (*EDITS, *SAME_FACTS):
        connection.execute('BEGIN')
        assert connection.execute(edit).rowcount > 0, edit
        complete = _outcome(store.assurance_ledger().verify_integrity)
        quick = _outcome(getattr(ledger, read))
        if isinstance(complete, str):
            assert quick == complete, edit
        else:
            accepted.append(edit)
            assert quick == (complete if read == 'reverify_integrity' else [event.event_hash for event in ledger.events()]), edit
        connection.rollback()
    assert accepted == SAME_FACTS


def test_a_rewritten_history_gives_its_own_head_and_nothing_to_sign(store, ledger):
    before = ledger.reverify_integrity()
    connection = store._connection()
    connection.execute(f'''UPDATE assurance_ledger SET payload='{{"decision_kind":"x","outcome":"y"}}' WHERE sequence={PROVED}''')
    rechain(connection)

    after = ledger.reverify_integrity()

    assert after == store.assurance_ledger().verify_integrity()
    assert (after.sequence, after.event_hash != before.event_hash) == (before.sequence, True)
    with pytest.raises(LedgerIntegrityError, match='rewritten'):
        ledger.verified_event_hashes()


def test_added_events_that_do_not_follow_the_proved_ones_are_refused(store, ledger):
    # Each of them and the head are right by themselves; only the link to the last proved event is not.
    rechain(store._connection(), first=ADDED, previous='9' * 64)
    for read in (ledger.reverify_integrity, ledger.verified_event_hashes, store.assurance_ledger().verify_integrity):
        with pytest.raises(LedgerIntegrityError, match='previous hash'):
            read()


def test_a_quick_read_decodes_only_events_added_since_the_complete_one(ledger, monkeypatch):
    head, decoded = _decoded(monkeypatch, ledger.reverify_integrity)
    assert decoded == ['decision.5', 'decision.6']
    assert head == ledger.head()
    hashes, decoded = _decoded(monkeypatch, ledger.verified_event_hashes)
    assert decoded == ['decision.5', 'decision.6']
    assert hashes == [event.event_hash for event in ledger.events()]


def test_every_other_read_starts_from_the_stored_events(store, ledger, monkeypatch):
    whole = [f'decision.{number}' for number in (2, 3, 4, 5, 6)]
    # A ledger that proved nothing yet has nothing to compare with.
    assert _decoded(monkeypatch, store.assurance_ledger().reverify_integrity)[1] == whole
    # The proof that ends a Doctor run, and any complete read, trusts no earlier one.
    assert _decoded(monkeypatch, ledger.verify_projection_consistency_boundary)[1] == whole
    assert _decoded(monkeypatch, ledger.verify_integrity)[1] == whole
