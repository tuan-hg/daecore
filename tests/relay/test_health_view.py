"""Relay-owned transport-authentication contract: tickets, envelope, health tiers."""
from __future__ import annotations

import io
import json
import urllib.request

import pytest

from tests.relay._support import load_relay

_SECRET = "attach-secret-under-test"


@pytest.fixture
def relay():
    return load_relay("daecore_relay_health_view")


class TestTicketShape:
    def test_ticket_header_is_the_authorization_header(self, relay):
        assert relay.ticket_header("v1.a.b.c") == {"Authorization": "Bearer v1.a.b.c"}

    def test_nonces_are_32_lower_hex_and_fresh(self, relay):
        first, second = relay.new_nonce(), relay.new_nonce()

        assert relay.is_nonce(first) and relay.is_nonce(second) and first != second
        assert not relay.is_nonce(first.upper())
        assert not relay.is_nonce(first[:-1])
        assert not relay.is_nonce(None)

    def test_format_and_parse_round_trip(self, relay):
        client, server = relay.new_nonce(), relay.new_nonce()
        mac = relay.client_ticket_mac(_SECRET, client, server)

        ticket = relay.format_ticket(client, server, mac)

        assert ticket.startswith(f"{relay.TICKET_VERSION}.")
        assert relay.parse_ticket(ticket) == (client, server, mac)

    @pytest.mark.parametrize("value", [
        None, "", "v1", "v2.a.b.c", "v1.short.short.mac",
        "v1." + "a" * 32 + "." + "b" * 32 + ".nothex",
        "v1." + "A" * 32 + "." + "b" * 32 + "." + "c" * 64,
        "v1." + "a" * 32 + "." + "b" * 32 + "." + "c" * 63,
        _SECRET,
    ])
    def test_anything_but_the_exact_shape_does_not_parse(self, relay, value):
        assert relay.parse_ticket(value) is None

    def test_the_answer_is_a_bucket_prefixed_keyed_digest_the_client_can_check(self, relay):
        client = relay.new_nonce()

        answer = relay.challenge_answer(_SECRET, client, 0x1234)
        mac = relay.client_ticket_mac(_SECRET, client, answer)

        assert relay.is_nonce(answer) and answer.startswith("00001234")
        assert relay.challenge_answer_bucket(answer) == 0x1234
        assert relay.challenge_answer_matches(_SECRET, client, answer)
        assert not relay.challenge_answer_matches("other-secret", client, answer)
        assert not relay.challenge_answer_matches(_SECRET, relay.new_nonce(), answer)
        assert relay.ticket_from_challenge(_SECRET, client, answer) == relay.format_ticket(
            client, answer, mac,
        )
        assert relay.ticket_from_challenge("other-secret", client, answer) is None
        assert not relay.proof_matches(mac, None)
        assert not relay.proof_matches(mac, "proöf")


class TestRefusalEnvelope:
    def test_unauthenticated_jsonrpc_error_echoes_the_id_and_carries_the_kind(self, relay):
        frame = relay.unauthenticated_jsonrpc_error(17)

        assert frame["jsonrpc"] == "2.0" and frame["id"] == 17
        assert frame["error"]["code"] == relay.UNAUTHENTICATED_ERROR_CODE
        assert frame["error"]["data"] == {
            "code": "not_authenticated", "retryable": False, "action_by": "operator",
            "action": "Reconnect the Daecore MCP server, which starts a current relay.",
            "kind": relay.UNAUTHENTICATED_KIND, "reconnect_required": True,
        }
        assert "reconnect" in frame["error"]["message"].lower()
        assert relay.is_unauthenticated_refusal(frame)

    def test_is_unauthenticated_refusal_recognizes_both_envelope_shapes(self, relay):
        assert relay.is_unauthenticated_refusal(
            {"error": "authentication required", "kind": relay.UNAUTHENTICATED_KIND},
        )
        assert not relay.is_unauthenticated_refusal({"error": "daemon draining"})
        assert not relay.is_unauthenticated_refusal(
            {"jsonrpc": "2.0", "id": 1, "error": {"code": -32600, "message": "bad"}},
        )
        assert not relay.is_unauthenticated_refusal("not a mapping")


class TestPublicHealthView:
    def test_projects_onto_the_public_field_set(self, relay):
        snapshot = {
            "pid": 1,
            "version": "0.2.0",
            "protocol_version": 1,
            "runtime_fingerprint": "fp",
            "started_at": 10.0,
            "drain": {"state": "active", "detail": "private"},
            "daecore_home": "/home",
            "attachments": {"conversation": 1},
        }

        view = relay.public_health_view(snapshot)

        assert set(view) == set(relay.PUBLIC_HEALTH_FIELDS)
        assert view["drain"] == {"state": "active"}
        assert relay.health_identifies_daecore(view)

    def test_never_invents_missing_fields(self, relay):
        assert relay.public_health_view({"pid": 7, "drain": "broken"}) == {"pid": 7, "drain": None}


class _Response(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _challenge_answering_urlopen(relay, seen: list, *, secret: str = _SECRET, health: dict):
    """A fake daemon: answers the challenge from its secret, then serves health."""

    def fake_urlopen(request: urllib.request.Request, timeout=None, *, certificate=None, on_connect=None):
        seen.append(request)
        if request.selector.endswith(relay.ATTACH_ROUTE_CHALLENGE):
            client_nonce = json.loads(request.data.decode())["nonce"]
            return _Response(json.dumps({
                "nonce": relay.challenge_answer(secret, client_nonce, 0),
            }).encode())
        return _Response(json.dumps(health).encode())

    return fake_urlopen


class TestAcquireTicket:
    def test_mints_a_ticket_only_after_the_answer_verifies(self, relay, monkeypatch):
        seen: list = []
        monkeypatch.setattr(
            relay, "urlopen", _challenge_answering_urlopen(relay, seen, health={}),
        )

        ticket = relay.acquire_ticket_detail("127.0.0.1", 7424, _SECRET)[0]

        client_nonce, server_nonce, mac = relay.parse_ticket(ticket)
        assert mac == relay.client_ticket_mac(_SECRET, client_nonce, server_nonce)
        assert [r.selector for r in seen] == [relay.ATTACH_ROUTE_CHALLENGE]
        assert seen[0].get_header("Authorization") is None

    def test_a_listener_holding_another_secret_yields_no_ticket(self, relay, monkeypatch):
        monkeypatch.setattr(
            relay, "urlopen",
            _challenge_answering_urlopen(relay, [], secret="squatter", health={}),
        )

        assert relay.acquire_ticket_detail("127.0.0.1", 7424, _SECRET)[0] is None

    @pytest.mark.parametrize("body", [
        b"not json", b"[]", b'{"nonce": "short", "proof": "x"}', b'{"proof": "x"}',
    ])
    def test_a_malformed_challenge_answer_yields_no_ticket(self, relay, monkeypatch, body):
        monkeypatch.setattr(relay, "urlopen", lambda *_a, **_k: _Response(body))

        assert relay.acquire_ticket_detail("127.0.0.1", 7424, _SECRET)[0] is None

    def test_an_unreachable_or_routeless_listener_yields_no_ticket(self, relay, monkeypatch):
        import urllib.error

        def refused(*_a, **_k):
            raise urllib.error.URLError(ConnectionRefusedError())

        monkeypatch.setattr(relay, "urlopen", refused)
        assert relay.acquire_ticket_detail("127.0.0.1", 7424, _SECRET)[0] is None

        def not_found(*_a, **_k):
            raise urllib.error.HTTPError("u", 404, "no route", {}, io.BytesIO(b""))

        monkeypatch.setattr(relay, "urlopen", not_found)
        assert relay.acquire_ticket_detail("127.0.0.1", 7424, _SECRET)[0] is None


class TestReadDaemonHealth:
    def test_without_a_secret_the_read_is_bare(self, relay, monkeypatch):
        seen: list = []
        monkeypatch.setattr(
            relay, "urlopen",
            _challenge_answering_urlopen(relay, seen, health={"pid": 1, "version": "v", "drain": {}}),
        )

        assert relay.read_daemon_health("127.0.0.1", 7424) == {"pid": 1, "version": "v", "drain": {}}
        assert [r.selector for r in seen] == [relay.HEALTH_ROUTE]
        assert seen[0].get_header("Authorization") is None

    def test_with_a_secret_the_read_carries_a_fresh_ticket(self, relay, monkeypatch):
        seen: list = []
        monkeypatch.setattr(
            relay, "urlopen",
            _challenge_answering_urlopen(relay, seen, health={"pid": 1, "daecore_home": "/h"}),
        )

        assert relay.read_daemon_health("127.0.0.1", 7424, secret=_SECRET) == {
            "pid": 1, "daecore_home": "/h",
        }
        assert [r.selector for r in seen] == [relay.ATTACH_ROUTE_CHALLENGE, relay.HEALTH_ROUTE]
        assert relay.parse_ticket(seen[1].get_header("Authorization").split(" ", 1)[1])

    def test_an_unproven_listener_yields_no_document_and_no_health_read(self, relay, monkeypatch):
        seen: list = []
        monkeypatch.setattr(
            relay, "urlopen",
            _challenge_answering_urlopen(relay, seen, secret="squatter", health={"pid": 1}),
        )

        assert relay.read_daemon_health("127.0.0.1", 7424, secret=_SECRET) is None
        assert [r.selector for r in seen] == [relay.ATTACH_ROUTE_CHALLENGE]
