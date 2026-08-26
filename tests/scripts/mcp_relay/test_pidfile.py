"""The native-free relay's pidfile parser mirrors the daemon contract exactly."""

from __future__ import annotations

import json
import os
import sys
import time

import pytest

from daecore.daemon import pidfile as daemon_pidfile
from tests.scripts.mcp_relay._attachment_support import TOKEN
from tests.scripts.mcp_relay._attachment_support import (
    current_pidfile_document as _current_document,
)
from tests.scripts.mcp_relay._support import LOOPBACK
from tests.scripts.mcp_relay._support import load_relay as _load_relay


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
    record = relay._parse_pidfile_document("4321")

    assert record == {
        "kind": "legacy",
        "schema": None,
        "state": "running",
        "pid": 4321,
        "fields": {"pid": 4321},
    }


def test_attach_parse_tolerates_whitespace_around_a_bare_integer(relay):
    """The daemon wrote-then-renamed, but a reader may still see stray newlines."""
    assert relay._parse_pidfile_document("  4321\n")["pid"] == 4321


def test_attach_parse_surfaces_the_current_schema_fields_verbatim(relay):
    """``fields`` is the relay's only route to host/port/timeout/attach token."""
    record = relay._parse_pidfile_document(_current_document())

    assert record["kind"] == "current"
    assert record["schema"] == relay._PIDFILE_SCHEMA
    assert record["state"] == "running"
    assert record["pid"] == 4321
    assert record["fields"]["attach_token"] == TOKEN
    assert record["fields"]["host"] == LOOPBACK
    assert record["fields"]["port"] == 7424
    assert record["fields"]["tool_timeout_sec"] == 30.0


def test_attach_parse_classifies_a_pre_schema_dict_as_legacy(relay):
    """A rich dict with no ``schema`` key predates the versioned contract."""
    document = json.dumps({"pid": 4321, "host": LOOPBACK, "port": 7424})

    record = relay._parse_pidfile_document(document)

    assert record["kind"] == "legacy"
    assert record["schema"] is None
    assert record["fields"]["host"] == LOOPBACK


def test_attach_parse_classifies_a_newer_schema_as_unsupported(relay):
    """A future daemon is readable enough to replace, never enough to trust."""
    document = json.dumps({"schema": relay._PIDFILE_SCHEMA + 1, "pid": 4321})

    record = relay._parse_pidfile_document(document)

    assert record["kind"] == "unsupported"
    assert record["schema"] == relay._PIDFILE_SCHEMA + 1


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
    assert relay._parse_pidfile_document(document) is None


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
    assert relay._parse_pidfile_document(document) is None


@pytest.mark.parametrize("document", ["null", "[4321]", '"4321"', "12.5", "true"])
def test_attach_parse_refuses_json_that_is_not_a_document(relay, document):
    """Valid JSON that is not an object carries no pidfile fields."""
    assert relay._parse_pidfile_document(document) is None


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
    document = json.dumps({"schema": relay._PIDFILE_SCHEMA, "pid": raw_pid})

    assert relay._parse_pidfile_document(document)["pid"] == expected


def test_attach_parse_defaults_a_missing_pid_to_absent(relay):
    document = json.dumps({"schema": relay._PIDFILE_SCHEMA, "host": LOOPBACK})

    assert relay._parse_pidfile_document(document)["pid"] is None


@pytest.mark.parametrize("state", [None, "", 7, {"phase": "running"}])
def test_attach_parse_defaults_an_unusable_state_to_running(relay, state):
    """A state a reader cannot use must not silently read as draining."""
    document = json.dumps({"schema": relay._PIDFILE_SCHEMA, "pid": 4321, "state": state})

    assert relay._parse_pidfile_document(document)["state"] == "running"


def test_attach_parse_keeps_a_declared_state(relay):
    document = _current_document(state=daemon_pidfile.STATE_DRAINING)

    assert relay._parse_pidfile_document(document)["state"] == "draining"


# --------------------------------------------------------------------------- #
# (b) Exact mirror compatibility with the daemon-side authority.
# --------------------------------------------------------------------------- #


def _assert_mirrors(relay, raw: str) -> dict | None:
    """Feed ONE identical document to both parsers and compare every field.

    Both sides are compared on the same string so this assertion isolates the
    parser contract from file-I/O behavior; both file readers independently
    enforce UTF-8.
    """
    mine = relay._parse_pidfile_document(raw)
    theirs = daemon_pidfile.parse_pidfile_document(raw)
    if theirs is None:
        assert mine is None, f"relay classified a document the daemon refuses: {mine!r}"
        return None
    assert mine is not None, "relay refused a document the daemon classifies"
    assert mine["kind"] == theirs.kind
    assert mine["schema"] == theirs.schema
    assert mine["state"] == theirs.state
    assert mine["pid"] == theirs.pid
    assert mine["fields"] == theirs.fields
    return mine


def test_attach_mirror_pins_the_schema_constant_to_the_daemon_authority(relay):
    """The mirrored constant is what decides current vs unsupported on both ends."""
    assert relay._PIDFILE_SCHEMA == daemon_pidfile.PIDFILE_SCHEMA


def test_attach_mirror_agrees_on_a_daemon_written_running_document(relay, tmp_path):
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

    mirrored = _assert_mirrors(relay, path.read_text(encoding="utf-8"))

    assert mirrored["kind"] == "current"
    assert mirrored["state"] == daemon_pidfile.STATE_RUNNING
    assert mirrored["fields"]["attach_token"] == record["attach_token"]


def test_attach_mirror_agrees_on_a_transitioned_draining_document(relay, tmp_path):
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

    mirrored = _assert_mirrors(relay, path.read_text(encoding="utf-8"))

    assert mirrored["state"] == daemon_pidfile.STATE_DRAINING
    assert mirrored["fields"]["host"] == LOOPBACK
    assert mirrored["fields"]["attach_token"] == TOKEN


@pytest.mark.parametrize(
    "document",
    [
        "4321",
        "  4321\n",
        "0",
        "-1",
        json.dumps({"pid": 4321, "host": LOOPBACK, "port": 7424, "version": "0.0.0"}),
        json.dumps({"pid": 4321, "state": "draining", "host": LOOPBACK}),
        json.dumps({"schema": 3, "pid": 4321, "host": LOOPBACK}),
        json.dumps({"schema": 99}),
        json.dumps({"schema": 1, "pid": 4321}),
        json.dumps({"schema": "2", "pid": 4321}),
        json.dumps({"schema": 2, "pid": "4321", "state": ""}),
        json.dumps({"schema": 2, "pid": None}),
        json.dumps({"schema": 2, "pid": 4321, "state": 7}),
        json.dumps([{"schema": 2, "pid": 4321}]),
        "null",
        "{not json",
        "",
        "   ",
    ],
)
def test_attach_mirror_agrees_field_for_field_across_every_document_shape(relay, document):
    """The battery the hand-maintained copy is pinned by.

    Every shape a released daemon wrote, plus the refusal branches where a
    drifting copy would otherwise disagree silently.
    """
    _assert_mirrors(relay, document)
