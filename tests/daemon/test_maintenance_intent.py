from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from daecore import lifecycle_gate
from daecore.daemon.maintenance import intent as intent_module
from daecore.daemon.maintenance.intent import (
    MAINTENANCE_INTENT_SCHEMA_VERSION,
    MaintenanceIntentConflictError,
    MaintenanceIntentError,
    MaintenanceIntentIntegrityError,
    begin_maintenance_intent,
    clear_maintenance_intent,
    maintenance_intent_path,
    read_maintenance_intent,
)
from daecore.daemon.spawn_guard import daemon_spawn_refusal
from daecore.lifecycle_gate import (
    LifecycleMode,
    acquire_lifecycle_lease,
    lifecycle_state_dir,
    process_start_identity,
)


@pytest.fixture
def isolated_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    system_home = tmp_path / "system-home"
    monkeypatch.setenv("DAECORE_HOME", str(system_home))
    if os.name == "nt":
        base = tmp_path / "local-app-data"
        monkeypatch.setenv("LOCALAPPDATA", str(base))
        return base / "DaecoreControl" / "control"
    base = tmp_path / "xdg-state"
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(base))
    return base / "daecore-control" / "control"


def _maintenance_lease(operation: str = "component promotion"):
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    assert attempt.lease is not None
    return attempt.lease


def _rehash_payload(payload: dict[str, Any]) -> None:
    fields = {key: value for key, value in payload.items() if key != "intent_hash"}
    canonical = json.dumps(
        fields,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    payload["intent_hash"] = hashlib.sha256(canonical).hexdigest()


def _valid_payload(isolated_control: Path) -> dict[str, Any]:
    lease = _maintenance_lease()
    try:
        record = begin_maintenance_intent(lease=lease)
    finally:
        lease.release()
    return record.as_dict()


def test_intent_uses_persistent_external_lifecycle_state(
    isolated_control: Path,
) -> None:
    path = maintenance_intent_path()

    assert path == lifecycle_state_dir() / "maintenance-intent.json"
    assert path.parent == isolated_control
    assert not path.is_relative_to(Path(os.environ["DAECORE_HOME"]).resolve(strict=False))
    if os.name != "nt":
        assert "XDG_RUNTIME_DIR" not in str(path)


@pytest.mark.parametrize("preexisting_disabled", [False, True])
def test_begin_round_trips_lease_identity_and_prior_disable_state(
    isolated_control: Path,
    preexisting_disabled: bool,
) -> None:
    disabled = Path(os.environ["DAECORE_HOME"]) / "disabled"
    if preexisting_disabled:
        disabled.parent.mkdir(parents=True)
        disabled.write_text('{"operator":true}\n', encoding="utf-8")
    before = disabled.read_bytes() if disabled.exists() else None
    lease = _maintenance_lease()
    try:
        record = begin_maintenance_intent(lease=lease)

        assert record.schema_version == MAINTENANCE_INTENT_SCHEMA_VERSION
        assert record.operation == lease.operation
        assert record.owner_pid == os.getpid()
        assert record.owner_start_identity == process_start_identity(os.getpid())
        assert record.correlation_id == lease.correlation_id
        assert record.preexisting_user_disabled is preexisting_disabled
        assert len(record.intent_hash) == 64
        assert read_maintenance_intent() == record
        assert json.loads(maintenance_intent_path().read_text(encoding="utf-8")) == (
            record.as_dict()
        )
    finally:
        lease.release()

    after = disabled.read_bytes() if disabled.exists() else None
    assert after == before


def test_absent_intent_reads_as_none(isolated_control: Path) -> None:
    assert read_maintenance_intent() is None


@pytest.mark.parametrize(
    ("case", "rehash"),
    [
        ("schema-missing", True),
        ("boolean-schema", True),
        ("schema-unsupported", True),
        ("unknown-field", True),
        ("blank-operation", True),
        ("space-padded-operation", True),
        ("boolean-pid", True),
        ("zero-pid", True),
        ("string-pid", True),
        ("missing-owner-start", True),
        ("blank-owner-start", True),
        ("uppercase-correlation", True),
        ("nonhex-correlation", True),
        ("short-correlation", True),
        ("integer-prior-disable", True),
        ("invalid-created-at", True),
        ("naive-created-at", True),
        ("malformed-hash", False),
        ("hash-mismatch", False),
    ],
)
def test_invalid_record_fails_closed_and_preserves_bytes(
    isolated_control: Path,
    case: str,
    rehash: bool,
) -> None:
    payload = _valid_payload(isolated_control)
    mutations = {
        "schema-missing": lambda p: p.pop("schema_version"),
        "boolean-schema": lambda p: p.__setitem__("schema_version", True),
        "schema-unsupported": lambda p: p.__setitem__("schema_version", 2),
        "unknown-field": lambda p: p.__setitem__("unexpected", "value"),
        "blank-operation": lambda p: p.__setitem__("operation", ""),
        "space-padded-operation": lambda p: p.__setitem__("operation", " padded "),
        "boolean-pid": lambda p: p.__setitem__("owner_pid", True),
        "zero-pid": lambda p: p.__setitem__("owner_pid", 0),
        "string-pid": lambda p: p.__setitem__("owner_pid", "7"),
        "missing-owner-start": lambda p: p.pop("owner_start_identity"),
        "blank-owner-start": lambda p: p.__setitem__("owner_start_identity", ""),
        "uppercase-correlation": lambda p: p.__setitem__(
            "correlation_id", str(p["correlation_id"]).upper()
        ),
        "nonhex-correlation": lambda p: p.__setitem__("correlation_id", "g" * 32),
        "short-correlation": lambda p: p.__setitem__("correlation_id", "a" * 31),
        "integer-prior-disable": lambda p: p.__setitem__("preexisting_user_disabled", 0),
        "invalid-created-at": lambda p: p.__setitem__("created_at", "not-a-time"),
        "naive-created-at": lambda p: p.__setitem__("created_at", "2026-07-17T12:00:00"),
        "malformed-hash": lambda p: p.__setitem__("intent_hash", "x"),
        "hash-mismatch": lambda p: p.__setitem__("operation", "changed operation"),
    }
    mutations[case](payload)
    if rehash:
        _rehash_payload(payload)
    hostile_bytes = json.dumps(payload).encode("utf-8")
    maintenance_intent_path().write_bytes(hostile_bytes)

    with pytest.raises(MaintenanceIntentIntegrityError):
        read_maintenance_intent()

    assert maintenance_intent_path().read_bytes() == hostile_bytes


@pytest.mark.parametrize("payload", [b"[]", b"{not-json", b"\xff"])
def test_invalid_document_fails_closed_and_is_not_rewritten(
    isolated_control: Path,
    payload: bytes,
) -> None:
    path = maintenance_intent_path()
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)

    with pytest.raises(MaintenanceIntentIntegrityError):
        read_maintenance_intent()

    assert path.read_bytes() == payload


def test_unreadable_intent_is_not_treated_as_absent(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_read(_path: Path) -> bytes:
        raise PermissionError("denied")

    from daecore import private_files
    read_bytes = private_files.read_control_bytes
    target = maintenance_intent_path()
    monkeypatch.setattr(
        private_files, "read_control_bytes",
        lambda path, **kwargs: fail_read(path) if path == target else read_bytes(path, **kwargs),
    )

    with pytest.raises(MaintenanceIntentIntegrityError, match="cannot read"):
        read_maintenance_intent()


def test_same_live_lease_reuses_exact_existing_record(isolated_control: Path) -> None:
    lease = _maintenance_lease()
    try:
        first = begin_maintenance_intent(lease=lease)
        second = begin_maintenance_intent(lease=lease)
    finally:
        lease.release()

    assert second == first


@pytest.mark.parametrize("action", ["begin", "clear"])
@pytest.mark.parametrize("write_fails", [False, True])
def test_intent_validation_serializes_with_heartbeat(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    write_fails: bool,
) -> None:
    lease = _maintenance_lease()
    paused = threading.Event()
    finish_write = threading.Event()
    handle = lease._handle
    guard = lease._write_guard

    class PausedTruncation:
        def __getattr__(self, name):
            return getattr(handle, name)

        def truncate(self):
            # BufferedRandom flushes pending bytes before resizing. Expose that
            # real window while a shorter heartbeat leaves trailing old bytes.
            handle.flush()
            paused.set()
            assert finish_write.wait(timeout=5)
            if write_fails:
                raise OSError("heartbeat truncation failed")
            return handle.truncate()

    class ResumeHeartbeatOnLock:
        def __enter__(self):
            if threading.current_thread() is not lease._heartbeat_thread:
                finish_write.set()
            guard.acquire()

        def __exit__(self, *_exc):
            guard.release()

    try:
        lease._stop_heartbeat.set()
        lease._heartbeat_thread.join(timeout=5)
        assert not lease._heartbeat_thread.is_alive()
        lease._payload["heartbeat_at"] = int(lease._payload["heartbeat_at"]) + 0.125
        lease.path.write_text(
            json.dumps(lease._payload, sort_keys=True, separators=(",", ":")), encoding="utf-8",
        )
        if action == "clear":
            begin_maintenance_intent(lease=lease)
        path = maintenance_intent_path()
        before = path.read_bytes() if path.exists() else None
        heartbeat = float(int(lease._payload["heartbeat_at"]) + 1)
        monkeypatch.setattr(lifecycle_gate.time, "time", lambda: heartbeat)
        monkeypatch.setattr(lifecycle_gate, "_HEARTBEAT_SECONDS", 0.001)
        lease._handle = PausedTruncation()
        lease._write_guard = ResumeHeartbeatOnLock()
        lease._stop_heartbeat.clear()
        lease.start_heartbeat()
        assert paused.wait(timeout=5)
        lease._stop_heartbeat.set()

        # Observers must still see the held OS lock without waiting for JSON.
        decision = lifecycle_gate.read_lifecycle_decision()
        assert decision.active is True
        assert decision.owner_pid is None
        assert daemon_spawn_refusal().active is True

        operation = begin_maintenance_intent if action == "begin" else clear_maintenance_intent
        if write_fails:
            with pytest.raises(MaintenanceIntentError, match="does not match"):
                operation(lease=lease)
            assert (path.read_bytes() if path.exists() else None) == before
        elif action == "begin":
            record = operation(lease=lease)
            assert record == read_maintenance_intent()
            assert record.correlation_id == lease.correlation_id
            assert record.owner_pid == os.getpid()
        else:
            assert operation(lease=lease) is True
            assert read_maintenance_intent() is None
    finally:
        finish_write.set()
        lease._stop_heartbeat.set()
        lease._heartbeat_thread.join(timeout=5)
        lease.release()
    assert not lease._heartbeat_thread.is_alive()


def test_valid_intent_from_another_owner_is_not_overwritten(
    isolated_control: Path,
) -> None:
    first_lease = _maintenance_lease("first operation")
    try:
        first = begin_maintenance_intent(lease=first_lease)
    finally:
        first_lease.release()
    before = maintenance_intent_path().read_bytes()
    second_lease = _maintenance_lease("second operation")
    try:
        with pytest.raises(MaintenanceIntentConflictError):
            begin_maintenance_intent(lease=second_lease)
    finally:
        second_lease.release()

    assert read_maintenance_intent() == first
    assert maintenance_intent_path().read_bytes() == before


def test_invalid_existing_intent_is_not_overwritten(isolated_control: Path) -> None:
    path = maintenance_intent_path()
    path.parent.mkdir(parents=True)
    raw = b'{"schema_version":999}'
    path.write_bytes(raw)
    lease = _maintenance_lease()
    try:
        with pytest.raises(MaintenanceIntentIntegrityError):
            begin_maintenance_intent(lease=lease)
    finally:
        lease.release()

    assert path.read_bytes() == raw


def test_a_damaged_intent_is_read_from_its_second_copy(isolated_control: Path) -> None:
    """Only damage falls back to the copy; a missing intent means no maintenance."""
    lease = _maintenance_lease()
    try:
        record = begin_maintenance_intent(lease=lease)
        path = maintenance_intent_path()
        copy = path.with_name(path.name + ".copy")
        assert copy.read_bytes() == path.read_bytes()

        path.write_bytes(path.read_bytes()[:40])
        assert read_maintenance_intent() == record

        copy.write_bytes(copy.read_bytes()[:40])
        with pytest.raises(MaintenanceIntentIntegrityError, match="not valid JSON"):
            read_maintenance_intent()

        path.unlink()
        assert read_maintenance_intent() is None
    finally:
        lease.release()


def test_recovery_puts_a_torn_intent_back_from_its_copy(isolated_control: Path) -> None:
    from daecore.daemon.maintenance.manifest import restore_torn_records

    lease = _maintenance_lease()
    try:
        begin_maintenance_intent(lease=lease)
        path = maintenance_intent_path()
        whole = path.read_bytes()
        path.write_bytes(whole[:40])
        restore_torn_records()
        assert path.read_bytes() == whole

        parses = b'{"schema_version": 0}'
        path.write_bytes(parses)
        restore_torn_records()
        assert path.read_bytes() == parses
    finally:
        lease.release()


def test_removing_an_intent_removes_its_second_copy(isolated_control: Path) -> None:
    lease = _maintenance_lease()
    try:
        begin_maintenance_intent(lease=lease)
        path = maintenance_intent_path()
        assert clear_maintenance_intent(lease=lease) is True
    finally:
        lease.release()

    assert not path.exists() and not path.with_name(path.name + ".copy").exists()


def test_publication_failure_is_reported_without_claiming_success(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(intent_module, "atomic_write_bytes", lambda *_args: False)
    lease = _maintenance_lease()
    try:
        with pytest.raises(MaintenanceIntentError, match="publish"):
            begin_maintenance_intent(lease=lease)
    finally:
        lease.release()

    assert read_maintenance_intent() is None


@pytest.mark.parametrize("mode", [LifecycleMode.STARTUP, LifecycleMode.HOST_CONFIG])
def test_nonmaintenance_lease_cannot_publish_intent(
    isolated_control: Path,
    mode: LifecycleMode,
) -> None:
    attempt = acquire_lifecycle_lease(mode, operation="wrong mode")
    assert attempt.lease is not None
    try:
        with pytest.raises(MaintenanceIntentError, match="maintenance lease"):
            begin_maintenance_intent(lease=attempt.lease)
    finally:
        attempt.lease.release()

    assert not maintenance_intent_path().exists()


def test_released_lease_cannot_publish_intent(isolated_control: Path) -> None:
    lease = _maintenance_lease()
    lease.release()

    with pytest.raises(MaintenanceIntentError, match="not active"):
        begin_maintenance_intent(lease=lease)

    assert not maintenance_intent_path().exists()


def test_mismatched_live_decision_cannot_publish_intent(
    isolated_control: Path,
) -> None:
    lease = _maintenance_lease()
    try:
        lease._stop_heartbeat.set()
        lease._heartbeat_thread.join(timeout=5)
        assert not lease._heartbeat_thread.is_alive()
        mismatch = json.loads(lease.path.read_bytes())
        mismatch["correlation_id"] = "0" * 32
        lease.path.write_text(json.dumps(mismatch), encoding="utf-8")
        with pytest.raises(MaintenanceIntentError, match="does not match"):
            begin_maintenance_intent(lease=lease)
    finally:
        lease.release()

    assert not maintenance_intent_path().exists()


def test_unavailable_process_identity_cannot_publish_intent(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lease = _maintenance_lease()
    monkeypatch.setattr(intent_module, "process_start_identity", lambda _pid: None)
    try:
        with pytest.raises(MaintenanceIntentError, match="process identity"):
            begin_maintenance_intent(lease=lease)
    finally:
        lease.release()

    assert not maintenance_intent_path().exists()


def test_unknown_prior_disable_state_blocks_publication(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.enablement import sentinel_path

    lease = _maintenance_lease()
    sentinel, real_lstat = os.fspath(sentinel_path("user")), os.lstat

    def lstat(path, *args, **kwargs):
        # Only the disable-state probe fails; Python 3.14's pathlib also
        # routes Path.lstat through os.lstat for unrelated checks.
        if os.fspath(path) == sentinel:
            raise PermissionError("denied")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(intent_module.os, "lstat", lstat)
    try:
        with pytest.raises(MaintenanceIntentError, match="disable state"):
            begin_maintenance_intent(lease=lease)
    finally:
        lease.release()

    assert not maintenance_intent_path().exists()


@pytest.mark.parametrize("preexisting_disabled", [False, True])
def test_clear_removes_only_matching_record_and_preserves_disable_state(
    isolated_control: Path,
    preexisting_disabled: bool,
) -> None:
    disabled = Path(os.environ["DAECORE_HOME"]) / "disabled"
    if preexisting_disabled:
        disabled.parent.mkdir(parents=True)
        disabled.write_text('{"operator":true}\n', encoding="utf-8")
    before = disabled.read_bytes() if disabled.exists() else None
    lease = _maintenance_lease()
    try:
        begin_maintenance_intent(lease=lease)
        assert clear_maintenance_intent(lease=lease) is True
        assert clear_maintenance_intent(lease=lease) is False
    finally:
        lease.release()

    assert read_maintenance_intent() is None
    after = disabled.read_bytes() if disabled.exists() else None
    assert after == before


def test_disable_created_during_maintenance_is_preserved_byte_for_byte(
    isolated_control: Path,
) -> None:
    disabled = Path(os.environ["DAECORE_HOME"]) / "disabled"
    lease = _maintenance_lease()
    try:
        begin_maintenance_intent(lease=lease)
        disabled.parent.mkdir(parents=True, exist_ok=True)
        operator_record = b'{"operator":true,"reason":"manual"}\n'
        disabled.write_bytes(operator_record)

        assert clear_maintenance_intent(lease=lease) is True
    finally:
        lease.release()

    assert disabled.read_bytes() == operator_record


def test_different_live_lease_cannot_clear_existing_intent(
    isolated_control: Path,
) -> None:
    first = _maintenance_lease("first operation")
    try:
        begin_maintenance_intent(lease=first)
    finally:
        first.release()
    before = maintenance_intent_path().read_bytes()
    second = _maintenance_lease("second operation")
    try:
        with pytest.raises(MaintenanceIntentConflictError):
            clear_maintenance_intent(lease=second)
    finally:
        second.release()

    assert maintenance_intent_path().read_bytes() == before


def test_invalid_intent_is_not_removed(isolated_control: Path) -> None:
    lease = _maintenance_lease()
    try:
        begin_maintenance_intent(lease=lease)
        path = maintenance_intent_path()
        raw = path.read_bytes().replace(b"component promotion", b"corrupted promotion")
        path.write_bytes(raw)

        with pytest.raises(MaintenanceIntentIntegrityError):
            clear_maintenance_intent(lease=lease)

        assert path.read_bytes() == raw
    finally:
        lease.release()


def test_unlink_failure_preserves_intent(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lease = _maintenance_lease()
    try:
        begin_maintenance_intent(lease=lease)
        before = maintenance_intent_path().read_bytes()
        unlink = Path.unlink
        target = maintenance_intent_path()

        def deny_intent(path, *args, **kwargs):
            if path == target:
                raise PermissionError("denied")
            return unlink(path, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", deny_intent)

        with pytest.raises(MaintenanceIntentError, match="remove"):
            clear_maintenance_intent(lease=lease)

        assert maintenance_intent_path().read_bytes() == before
    finally:
        lease.release()


def test_released_lease_cannot_clear_intent(isolated_control: Path) -> None:
    lease = _maintenance_lease()
    begin_maintenance_intent(lease=lease)
    lease.release()
    before = maintenance_intent_path().read_bytes()

    with pytest.raises(MaintenanceIntentError, match="not active"):
        clear_maintenance_intent(lease=lease)

    assert maintenance_intent_path().read_bytes() == before


def test_released_lease_keeps_daemon_spawn_fenced(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.daemon import spawn_guard

    lease = _maintenance_lease()
    begin_maintenance_intent(lease=lease)
    lease.release()
    monkeypatch.setattr(spawn_guard, "uninstall_spawn_refusal", lambda **_kw: None)
    monkeypatch.setattr(spawn_guard, "user_disabled_spawn_refusal", lambda: None)

    assert read_maintenance_intent() is not None
    refusal = spawn_guard.daemon_spawn_refusal()
    assert refusal is not None
    assert refusal.active is True
    assert refusal.mode is LifecycleMode.MAINTENANCE
    assert refusal.operation == lease.operation
    assert refusal.correlation_id == lease.correlation_id
    assert refusal.retryable is True


def test_corrupt_intent_fails_spawn_closed_without_rewrite(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.daemon import spawn_guard

    path = maintenance_intent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b'{"schema_version":999}'
    path.write_bytes(raw)
    monkeypatch.setattr(spawn_guard, "uninstall_spawn_refusal", lambda **_kw: None)
    monkeypatch.setattr(spawn_guard, "user_disabled_spawn_refusal", lambda: None)

    refusal = spawn_guard.daemon_spawn_refusal()

    assert refusal is not None
    assert refusal.active is True
    assert refusal.mode is LifecycleMode.MAINTENANCE
    assert refusal.retryable is True
    assert "maintenance intent" in refusal.reason
    assert path.read_bytes() == raw


def test_direct_serve_refuses_durable_intent_after_owner_exit(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from argparse import Namespace

    import daecore.cli.commands.serve as serve_command
    import daecore.daemon_process.serve as daemon_serve
    from daecore import exit_codes

    lease = _maintenance_lease("component promotion")
    begin_maintenance_intent(lease=lease)
    lease.release()
    monkeypatch.setattr(
        daemon_serve,
        '_serve_with_lifecycle_lease',
        lambda *_args, **_kwargs: pytest.fail(
            "durable intent must refuse direct daemon startup"
        ),
    )

    rc = serve_command.cmd_serve(
        Namespace(
            host="127.0.0.1",
            port=7424,
            pidfile=str(tmp_path / "daemon.pid"),
            allow_remote=False,
        )
    )

    assert rc == exit_codes.FAILED
    payload = json.loads(capsys.readouterr().err.strip())
    assert payload["kind"] == "daecore.lifecycle.maintenance"
    assert payload["operation"] == "component promotion"
    assert payload["retryable"] is True
