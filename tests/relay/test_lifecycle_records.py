"""Relay-owned lifecycle records: refusal shapes, validators, and control paths."""
from __future__ import annotations

import os

import pytest

from tests.relay._support import load_relay as _load_relay


@pytest.fixture
def relay():
    return _load_relay()


def _intent(relay, **overrides):
    fields = {
        "schema_version": 1,
        "operation": "uninstall",
        "owner_pid": 4321,
        "owner_start_identity": "start-1",
        "correlation_id": "a" * 32,
        "preexisting_user_disabled": False,
        "created_at": "2026-09-02T10:00:00Z",
    }
    fields.update({key: value for key, value in overrides.items() if key != "intent_hash"})
    try:
        intent_hash = relay.canonical_sha256(fields)
    except UnicodeError:
        intent_hash = "0" * 64
    return {**fields, "intent_hash": overrides.get("intent_hash", intent_hash)}


def test_valid_intent_passes(relay):
    assert relay.validate_maintenance_intent(_intent(relay)) is None


def test_intent_accepts_a_lowercase_zulu_suffix(relay):
    """The daemon's parser always accepted ``z``; the relay's copy did not."""
    payload = _intent(relay, created_at="2026-09-02T10:00:00z")

    assert relay.validate_maintenance_intent(payload) is None


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"schema_version": 2}, "unsupported maintenance intent schema"),
        ({"operation": " uninstall"}, "maintenance intent operation is invalid"),
        ({"operation": "\ud800"}, "maintenance intent operation is invalid"),
        ({"owner_pid": True}, "maintenance intent owner PID is invalid"),
        ({"correlation_id": "A" * 32}, "maintenance intent correlation id is invalid"),
        ({"created_at": "2026-09-02T10:00:00"}, "maintenance intent creation time is invalid"),
        # fromisoformat accepts any separator, including one UTF-8 cannot encode.
        (
            {"created_at": "2026-09-02" + chr(0xD800) + "10:00:00Z"},
            "maintenance intent creation time is invalid",
        ),
        ({"intent_hash": "0" * 64}, "maintenance intent hash mismatch"),
    ],
)
def test_intent_defects_name_the_field(relay, overrides, reason):
    assert relay.validate_maintenance_intent(_intent(relay, **overrides)) == reason


def test_intent_with_an_extra_field_is_refused(relay):
    payload = {**_intent(relay), "note": "x"}

    assert relay.validate_maintenance_intent(payload) == (
        "maintenance intent fields do not match the supported schema"
    )


def _journal(relay, **overrides):
    intent = {
        "purge": False,
        "system_home": os.path.abspath(os.sep + "daecore-home"),
        "store_targets": [],
        "key_deletion": None,
        "bundle_proof": {"home": "x"},
        "manifest": {"record_count": 0},
        "home_id": None,
        "host_items": [],
    }
    intent.update(overrides.pop("intent", {}))
    payload = {
        "schema_version": 2,
        "transaction_id": "tx-1",
        "plan_hash": relay.canonical_sha256(intent),
        "phase": "complete",
        "intent": intent,
        "completed_steps": ["a"],
        "created_at": "2026-09-02T10:00:00Z",
        "updated_at": "2026-09-02T10:00:01Z",
        "disposition": "uninstalled",
        "last_error": None,
    }
    payload.update(overrides)
    return payload


def test_valid_journal_passes(relay):
    assert relay.validate_uninstall_journal(_journal(relay)) is None


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"schema_version": 1}, "unsupported uninstall journal schema"),
        ({"plan_hash": "0" * 64}, "uninstall journal plan hash mismatch"),
        ({"phase": "weird"}, "uninstall transaction phase is invalid"),
        ({"phase": []}, "uninstall transaction phase is invalid"),
        (
            {"disposition": "purged"},
            "completed uninstall journal disposition is inconsistent with intent",
        ),
        ({"phase": "committed"}, "recoverable uninstall journal disposition is invalid"),
        (
            {"intent": {"scope": "user"}},
            "uninstall journal intent fields do not match the supported schema",
        ),
        ({"intent": {"store_targets": "x"}}, "uninstall journal store targets are invalid"),
    ],
)
def test_journal_defects_name_the_field(relay, overrides, reason):
    assert relay.validate_uninstall_journal(_journal(relay, **overrides)) == reason


def test_journal_whose_intent_has_no_utf8_form_is_refused(relay):
    payload = _journal(relay)
    # JSON decoding accepts an escaped lone surrogate, which UTF-8 cannot encode.
    payload["intent"] = {**payload["intent"], "note": chr(0xD800)}

    assert relay.validate_uninstall_journal(payload) == "uninstall journal plan hash mismatch"


def test_disable_lease_refusals_carry_the_disabled_kind(relay):
    disabled = relay.maintenance_refusal(reason="r", operation="disable")
    other = relay.maintenance_refusal(reason="r", operation="uninstall")

    assert (disabled["kind"], other["kind"]) == (
        relay.LIFECYCLE_DISABLED_KIND, relay.LIFECYCLE_MAINTENANCE_KIND,
    )


def test_uninstall_verdict_is_retryable_only_while_pending(relay):
    pending = relay.uninstall_recovery_refusal(status="pending", spawn_allowed=False, reason="r")
    done = relay.uninstall_recovery_refusal(status="uninstalled", spawn_allowed=False, reason="r")

    assert (pending["retryable"], done["retryable"]) == (True, False)
    assert set(done) == {
        "kind", "status", "spawn_allowed", "retryable", "reason",
        "transaction_id", "disposition", "applied",
    }


def test_control_paths_inside_the_home_are_refused_and_fail_closed(relay, tmp_path, monkeypatch):
    """A control root that a purge would delete is never trusted; every native
    barrier reports the fault as a retryable refusal instead of crashing."""
    home = tmp_path / "home"
    monkeypatch.setenv("DAECORE_HOME", str(home))
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", str(home / "local"))
    else:
        monkeypatch.setenv("XDG_STATE_HOME", str(home / "state"))
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)

    with pytest.raises(relay.UnsafeControlPathError):
        relay.lifecycle_state_dir(home)
    lease = relay._native_lifecycle_spawn_refusal()
    assert lease["kind"] == relay.LIFECYCLE_MAINTENANCE_KIND
    assert "cannot verify lifecycle control lease" in lease["reason"]
    assert relay._native_uninstall_spawn_refusal()["status"] == "failed"
    assert "unavailable" in relay._native_maintenance_artifact_refusal()["reason"]


def test_an_unreadable_lifecycle_file_refuses_instead_of_reading_free(relay, tmp_path, monkeypatch):
    import errno
    import pathlib

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    else:
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    path = relay.lifecycle_lock_path(relay.daecore_home())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"{}")
    stat, exists = pathlib.Path.stat, pathlib.Path.exists

    def denied_stat(self, *args, **kwargs):
        if self == path:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(self))
        return stat(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patches:
        # Python 3.14's Path.exists() reads a file it cannot stat as absent.
        patches.setattr(pathlib.Path, "stat", denied_stat)
        patches.setattr(pathlib.Path, "exists", lambda self, **kwargs: self != path and exists(self, **kwargs))
        lease = relay._native_lifecycle_spawn_refusal()
    assert lease is not None and lease["kind"] == relay.LIFECYCLE_MAINTENANCE_KIND
    assert lease["retryable"] is True and "cannot verify lifecycle control lease" in lease["reason"]


def test_runtime_pointer_marker_semantics(relay, tmp_path):
    marker = tmp_path / "current"
    marker.write_text("", encoding="utf-8")
    assert relay.read_runtime_pointer(marker) is None

    # A pointer names an absolute folder, in the running system's own form.
    target = tmp_path / "x" / "runtime"
    marker.write_text(f" {target} \n", encoding="utf-8")
    assert relay.read_runtime_pointer(marker) == target

    assert relay.read_runtime_pointer(tmp_path / "missing") is None
