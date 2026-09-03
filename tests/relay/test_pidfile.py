"""The relay-owned pidfile parser classifies every document the daemon writes."""

from __future__ import annotations

import json
import os
import sys
import time

import pytest

from daecore.daemon import pidfile as daemon_pidfile
from tests.relay._attachment_support import TOKEN
from tests.relay._attachment_support import (
    current_pidfile_document as _current_document,
)
from tests.relay._support import LOOPBACK
from tests.relay._support import load_relay as _load_relay


@pytest.fixture
def relay():
    return _load_relay()


# --------------------------------------------------------------------------- #
# Pidfile documents.
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# (a) Document classification.
# --------------------------------------------------------------------------- #


def test_attach_parse_reads_a_bare_integer_as_a_legacy_running_daemon(relay):
    """A pre-schema daemon wrote nothing but its pid; it still classifies."""
    record = relay.parse_pidfile_document("4321")

    assert record == {
        "kind": "legacy",
        "schema": None,
        "state": "running",
        "pid": 4321,
        "fields": {"pid": 4321},
    }


def test_attach_parse_tolerates_whitespace_around_a_bare_integer(relay):
    """The daemon wrote-then-renamed, but a reader may still see stray newlines."""
    assert relay.parse_pidfile_document("  4321\n")["pid"] == 4321


def test_attach_parse_surfaces_the_current_schema_fields_verbatim(relay):
    """``fields`` is the relay's only route to host/port/timeout/attach token."""
    record = relay.parse_pidfile_document(_current_document())

    assert record["kind"] == "current"
    assert record["schema"] == relay.PIDFILE_SCHEMA
    assert record["state"] == "running"
    assert record["pid"] == 4321
    assert record["fields"]["attach_token"] == TOKEN
    assert record["fields"]["host"] == LOOPBACK
    assert record["fields"]["port"] == 7424
    assert record["fields"]["tool_timeout_sec"] == 30.0


def test_attach_parse_classifies_a_pre_schema_dict_as_legacy(relay):
    """A rich dict with no ``schema`` key predates the versioned contract."""
    document = json.dumps({"pid": 4321, "host": LOOPBACK, "port": 7424})

    record = relay.parse_pidfile_document(document)

    assert record["kind"] == "legacy"
    assert record["schema"] is None
    assert record["fields"]["host"] == LOOPBACK


def test_attach_parse_classifies_a_newer_schema_as_unsupported(relay):
    """A future daemon is readable enough to replace, never enough to trust."""
    document = json.dumps({"schema": relay.PIDFILE_SCHEMA + 1, "pid": 4321})

    record = relay.parse_pidfile_document(document)

    assert record["kind"] == "unsupported"
    assert record["schema"] == relay.PIDFILE_SCHEMA + 1


@pytest.mark.parametrize(
    "document",
    [
        json.dumps({"schema": 1, "pid": 4321}),
        json.dumps({"schema": "2", "pid": 4321}),
        json.dumps({"schema": 1.5, "pid": 4321}),
    ],
)
def test_attach_parse_refuses_a_schema_value_no_release_ever_wrote(relay, document):
    """Neither current nor newer: refuse to classify rather than guess."""
    assert relay.parse_pidfile_document(document) is None


@pytest.mark.parametrize(
    "document",
    [
        "",
        "   ",
        "\n\t ",
        "{not json",
        '{"schema": 2, "pid": 4321',
    ],
)
def test_attach_parse_treats_an_unreadable_document_as_absent(relay, document):
    """A mid-write or truncated file must read as absent, never as a daemon."""
    assert relay.parse_pidfile_document(document) is None


@pytest.mark.parametrize("document", ["null", "[4321]", '"4321"', "12.5", "true"])
def test_attach_parse_refuses_json_that_is_not_a_document(relay, document):
    """Valid JSON that is not an object carries no pidfile fields."""
    assert relay.parse_pidfile_document(document) is None


@pytest.mark.parametrize(
    ("raw_pid", "expected"),
    [
        ("4321", 4321),  # a string pid coerces
        (4321.9, 4321),  # a float truncates, it does not round
        (None, None),  # an explicit null is absent, not zero
        ("not-a-pid", None),
        ([4321], None),
    ],
)
def test_attach_parse_coerces_the_pid_without_inventing_one(relay, raw_pid, expected):
    document = json.dumps({"schema": relay.PIDFILE_SCHEMA, "pid": raw_pid})

    assert relay.parse_pidfile_document(document)["pid"] == expected


def test_attach_parse_defaults_a_missing_pid_to_absent(relay):
    document = json.dumps({"schema": relay.PIDFILE_SCHEMA, "host": LOOPBACK})

    assert relay.parse_pidfile_document(document)["pid"] is None


@pytest.mark.parametrize("state", [None, "", 7, {"phase": "running"}])
def test_attach_parse_defaults_an_unusable_state_to_running(relay, state):
    """A state a reader cannot use must not silently read as draining."""
    document = json.dumps({"schema": relay.PIDFILE_SCHEMA, "pid": 4321, "state": state})

    assert relay.parse_pidfile_document(document)["state"] == "running"


def test_attach_parse_keeps_a_declared_state(relay):
    document = _current_document(state=daemon_pidfile.STATE_DRAINING)

    assert relay.parse_pidfile_document(document)["state"] == "draining"


# --------------------------------------------------------------------------- #
# (b) Round trip with the daemon's pidfile writer.
# --------------------------------------------------------------------------- #


def test_daemon_written_running_document_parses_as_current(relay, tmp_path):
    """The exact bytes ``write_pidfile`` publishes for a live daemon."""
    record = daemon_pidfile.running_record(
        pid=os.getpid(),
        host=LOOPBACK,
        port=7424,
        started_at=time.time(),
        tool_timeout_sec=45.0,
        version="0.0.0-test",
        runtime_fingerprint="fingerprint-under-test",
        python_executable=sys.executable,
        config=str(tmp_path / "daecore.toml"),
        attach_token=daemon_pidfile.mint_attach_token(),
        process_executable=sys.executable,
    )
    path = tmp_path / "daemon.pid"
    daemon_pidfile.write_pidfile(path, record)

    mirrored = relay.parse_pidfile_document(path.read_text(encoding="utf-8"))

    assert mirrored["kind"] == "current"
    assert mirrored["state"] == daemon_pidfile.STATE_RUNNING
    assert mirrored["fields"]["attach_token"] == record["attach_token"]


def test_transitioned_draining_document_keeps_identity(relay, tmp_path):
    """A state transition rewrites the whole document; identity must survive."""
    path = tmp_path / "daemon.pid"
    daemon_pidfile.write_pidfile(
        path,
        daemon_pidfile.running_record(
            pid=os.getpid(),
            host=LOOPBACK,
            port=7424,
            started_at=time.time(),
            tool_timeout_sec=None,
            version="0.0.0-test",
            runtime_fingerprint="fingerprint-under-test",
            python_executable=sys.executable,
            config=None,
            attach_token=TOKEN,
        ),
    )
    daemon_pidfile.transition_state(path, daemon_pidfile.STATE_DRAINING, pid=os.getpid())

    mirrored = relay.parse_pidfile_document(path.read_text(encoding="utf-8"))

    assert mirrored["state"] == daemon_pidfile.STATE_DRAINING
    assert mirrored["fields"]["host"] == LOOPBACK
    assert mirrored["fields"]["attach_token"] == TOKEN
