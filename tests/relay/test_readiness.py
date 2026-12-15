"""Startup identity and lease credential boundaries."""

from __future__ import annotations

import pytest

from tests.relay._attachment_support import TOKEN
from tests.relay._attachment_support import (
    current_pidfile_document as _current_document,
)
from tests.relay._attachment_support import write_pidfile as _write_pidfile
from tests.relay._support import load_relay as _load_relay


@pytest.fixture
def relay():
    return _load_relay()


def test_local_identity_binds_health_pid_to_the_pidfile(relay, monkeypatch):
    monkeypatch.setattr(
        relay,
        "read_daemon_health",
        lambda *_a, **_k: {
            "pid": 4242,
            "version": "0.2.0",
            "drain": {},
        },
    )
    monkeypatch.setattr(
        relay,
        "_read_pidfile_record",
        lambda: {
            "kind": "current",
            "state": "running",
            "fields": {
                "pid": 4242,
                "host": "127.0.0.1",
                "port": 7424,
            },
        },
    )

    assert relay._local_daemon_identity("127.0.0.1", 7424) is True

    monkeypatch.setattr(
        relay,
        "read_daemon_health",
        lambda *_a, **_k: {
            "pid": 9999,
            "version": "foreign",
            "drain": {},
        },
    )
    assert relay._local_daemon_identity("127.0.0.1", 7424) is False


def test_attachment_credentials_refuse_a_different_loopback_listener(
    relay,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(
        tmp_path,
        _current_document(host="localhost", port=7424),
    )
    monkeypatch.setattr(
        relay,
        "read_daemon_health",
        lambda *_a, **_k: {"pid": 4321, "version": "test", "drain": {}},
    )

    assert relay.attachment_credentials("127.0.0.1", 7424) is None
    assert relay.attachment_credentials("::1", 7424) is None
    assert relay.attachment_credentials("localhost", 7424) == (
        "localhost",
        7424,
        TOKEN,
    )


def test_attachment_credentials_reject_port_reuse_before_disclosing_the_token(
    relay,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(tmp_path, _current_document(pid=4321))
    monkeypatch.setattr(
        relay,
        "read_daemon_health",
        lambda *_a, **_k: {"pid": 9999, "version": "other", "drain": {}},
    )

    assert relay.attachment_credentials("127.0.0.1", 7424) is None


def test_attachment_credentials_reject_a_boolean_port(
    relay,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(tmp_path, _current_document(port=True))

    assert relay.attachment_credentials("127.0.0.1", 1) is None


@pytest.mark.parametrize(
    "read",
    [
        lambda relay: relay._local_daemon_identity("127.0.0.1", 7424),
        lambda relay: relay.attachment_credentials("127.0.0.1", 7424),
    ],
    ids=["identity", "credentials"],
)
def test_a_published_port_beyond_float_range_is_unusable(relay, monkeypatch, tmp_path, read):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    # Serialized as Infinity, which JSON decoding also yields for 1e400.
    _write_pidfile(tmp_path, _current_document(port=float("inf")))
    monkeypatch.setattr(
        relay, "read_daemon_health", lambda *_a, **_k: {"pid": 4321, "version": "x", "drain": {}},
    )

    assert read(relay) in (None, False)


def test_attachment_credentials_reject_a_non_ascii_token(
    relay,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(tmp_path, _current_document(attach_token="caf\u00e9"))

    assert relay.attachment_credentials("127.0.0.1", 7424) is None
