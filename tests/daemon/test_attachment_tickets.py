"""The registry's stateless challenge: answers, single-use tickets, and the window."""
from __future__ import annotations

from daecore.daemon.attachments import AttachmentRegistry
from daecore.relay_support import protocol

_SECRET = 'attach-secret-under-test'


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _registry(clock: _Clock | None = None) -> AttachmentRegistry:
    registry = AttachmentRegistry(monotonic=clock or _Clock())
    registry.install_attach_token(_SECRET)
    return registry


def _ticket(registry: AttachmentRegistry, secret: str = _SECRET) -> str:
    """Derive a ticket exactly as every first-party client does."""
    client_nonce = protocol.new_nonce()
    answer = registry.issue_challenge(client_nonce)
    ticket = protocol.ticket_from_challenge(secret, client_nonce, answer)
    assert ticket is not None
    return ticket


def test_a_challenge_answers_with_this_buckets_keyed_answer_and_stores_nothing():
    clock = _Clock()
    registry = _registry(clock)
    client_nonce = protocol.new_nonce()

    answer = registry.issue_challenge(client_nonce)

    assert answer == protocol.challenge_answer(
        _SECRET, client_nonce, protocol.challenge_bucket(clock.now),
    )
    assert protocol.is_nonce(answer) and answer != client_nonce
    assert registry.issue_challenge(client_nonce) == answer
    assert registry._spent == {}


def test_malformed_nonces_and_a_missing_secret_issue_nothing():
    registry = _registry()
    assert registry.issue_challenge('short') is None
    assert registry.issue_challenge(protocol.new_nonce().upper()) is None
    assert registry.issue_challenge(None) is None

    bare = AttachmentRegistry()
    assert bare.issue_challenge(protocol.new_nonce()) is None


def test_a_ticket_is_valid_exactly_once():
    registry = _registry()
    ticket = _ticket(registry)

    assert registry.ticket_valid(ticket) is True
    assert registry.ticket_valid(ticket) is False


def test_a_forged_authenticator_neither_passes_nor_spends_the_honest_ticket():
    registry = _registry()
    client_nonce = protocol.new_nonce()
    answer = registry.issue_challenge(client_nonce)
    forged = protocol.format_ticket(
        client_nonce, answer, protocol.client_ticket_mac('other', client_nonce, answer),
    )
    honest = protocol.ticket_from_challenge(_SECRET, client_nonce, answer)

    assert registry.ticket_valid(forged) is False
    assert registry.ticket_valid(honest) is True


def test_an_answer_minted_by_another_secret_is_refused():
    clock = _Clock()
    registry = _registry(clock)
    client_nonce = protocol.new_nonce()
    answer = protocol.challenge_answer('squatter', client_nonce, protocol.challenge_bucket(clock.now))

    assert protocol.ticket_from_challenge(_SECRET, client_nonce, answer) is None
    assert registry.ticket_valid(protocol.format_ticket(
        client_nonce, answer, protocol.client_ticket_mac(_SECRET, client_nonce, answer),
    )) is False


def test_a_ticket_bound_to_another_client_nonce_is_refused():
    registry = _registry()
    answer = registry.issue_challenge(protocol.new_nonce())
    other = protocol.new_nonce()

    assert registry.ticket_valid(protocol.format_ticket(
        other, answer, protocol.client_ticket_mac(_SECRET, other, answer),
    )) is False


def test_an_answer_verifies_through_the_next_bucket_and_not_beyond():
    clock = _Clock()
    registry = _registry(clock)
    kept = _ticket(registry)
    expired = _ticket(registry)
    clock.now += protocol.CHALLENGE_TTL_SEC

    assert registry.ticket_valid(kept) is True
    clock.now += protocol.CHALLENGE_TTL_SEC
    assert registry.ticket_valid(expired) is False


def test_spent_tickets_are_forgotten_once_their_window_closes():
    clock = _Clock()
    registry = _registry(clock)
    assert registry.ticket_valid(_ticket(registry)) is True
    assert len(registry._spent) == 1
    clock.now += 2 * protocol.CHALLENGE_TTL_SEC

    assert registry.ticket_valid(_ticket(registry)) is True
    assert len(registry._spent) == 1


def test_rotating_the_secret_invalidates_outstanding_tickets():
    registry = _registry()
    ticket = _ticket(registry)
    registry.install_attach_token('next-run')

    assert registry.ticket_valid(ticket) is False


def test_unparseable_tickets_are_refused_without_touching_the_spent_set():
    registry = _registry()
    assert registry.ticket_valid(_ticket(registry)) is True

    assert registry.ticket_valid(_SECRET) is False
    assert registry.ticket_valid(None) is False
    assert len(registry._spent) == 1
