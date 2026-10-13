"""Fail-closed breach sentinel and trusted-restore recovery tests."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def _open_ledger(tmp_path: Path):
    from daecore.storage.meta_store import open_meta_store

    store = open_meta_store(tmp_path, b"b" * 32)
    return store, store.assurance_ledger()


def _seed_breach(home: Path):
    from daecore.assurance.integrity.breach import BreachKind, BreachState, BreachWatcher

    watcher = BreachWatcher(home)
    state = BreachState(
        active=True,
        kind=BreachKind.PAGE_CHECKSUM_MISMATCH,
        stream="assurance_ledger",
        row_index=4,
        detected_at="2026-08-14T00:00:00Z",
        detail="integrity_check_failed",
    )
    assert watcher._persist_state(state)
    return watcher, state


def _recoverable_owner(tmp_path: Path):
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.proof import AssuranceIntegrityOwner
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        write_signed_checkpoint,
    )

    store, ledger = _open_ledger(tmp_path)
    ledger.append(
        AssuranceEventType.DECISION_COMMITTED,
        {"decision_kind": "trusted-restore-test", "outcome": "accepted"},
        correlation_id="trusted-restore-test",
    )
    write_signed_checkpoint(
        meta_store=store,
        ledger=ledger,
        signing_seed=derive_signing_seed(b"b" * 32),
        checkpoint_id="trusted-restore-test",
    )
    watcher, _ = _seed_breach(tmp_path)
    owner = AssuranceIntegrityOwner(
        home=tmp_path,
        ledger=ledger,
        meta_store=store,
        master_key=b"b" * 32,
        watcher=watcher,
    )
    return store, ledger, watcher, owner


def test_default_state_is_healthy_and_recall_is_allowed(tmp_path: Path) -> None:
    from daecore.assurance.integrity.breach import BreachWatcher

    watcher = BreachWatcher(tmp_path)
    assert watcher.current_state().active is False
    watcher.assert_recall_allowed()


def test_unreadable_sentinel_fails_closed(tmp_path: Path) -> None:
    from daecore.assurance.integrity.breach import (
        BREACH_SENTINEL_FILENAME,
        BreachKind,
        BreachWatcher,
    )

    (tmp_path / BREACH_SENTINEL_FILENAME).write_text("not json", encoding="utf-8")
    state = BreachWatcher(tmp_path).current_state()

    assert state.active is True
    assert state.kind == BreachKind.SCHEMA_VALIDATION


@pytest.mark.parametrize("payload", ['[]', '{"active": false}'])
def test_existing_sentinel_cannot_claim_a_healthy_gate(
    tmp_path: Path,
    payload: str,
) -> None:
    from daecore.assurance.integrity.breach import (
        BREACH_SENTINEL_FILENAME,
        BreachWatcher,
    )

    (tmp_path / BREACH_SENTINEL_FILENAME).write_text(payload, encoding="utf-8")

    assert BreachWatcher(tmp_path).current_state().active is True


def test_integrity_failure_records_only_a_stable_reason_code(tmp_path: Path) -> None:
    from daecore.assurance.integrity.breach import (
        BREACH_SENTINEL_FILENAME,
        BreachKind,
        BreachWatcher,
    )

    watcher = BreachWatcher(tmp_path)
    state = watcher.record_integrity_failure("ledger_hash_mismatch")
    payload = json.loads((tmp_path / BREACH_SENTINEL_FILENAME).read_text(encoding="utf-8"))

    assert state.kind == BreachKind.LEDGER_INTEGRITY
    assert state.stream == "assurance_ledger"
    assert payload["detail"] == "ledger_hash_mismatch"
    with pytest.raises(ValueError, match="stable reason code"):
        watcher.record_integrity_failure("private path: C:/Users/operator")


def test_breach_state_round_trips_through_atomic_sentinel(tmp_path: Path) -> None:
    watcher, expected = _seed_breach(tmp_path)

    assert watcher.current_state() == expected
    assert not watcher.sentinel_path.with_name(watcher.sentinel_path.name + ".tmp").exists()


def test_breach_publication_preserves_a_preplaced_temporary_hardlink(tmp_path):
    from daecore.assurance.integrity.breach import BREACH_SENTINEL_FILENAME

    protected = tmp_path / 'private'
    protected.write_bytes(b'protected original')
    temporary = tmp_path / (BREACH_SENTINEL_FILENAME + '.tmp')
    temporary.hardlink_to(protected)
    watcher, _state = _seed_breach(tmp_path)
    assert watcher.current_state().active
    assert protected.read_bytes() == b'protected original'
    assert temporary.exists()


def test_unwritable_sentinel_latches_the_process_gate(tmp_path: Path) -> None:
    from daecore.assurance.integrity.breach import (
        _VOLATILE_BREACH_LOCK,
        _VOLATILE_BREACHES,
        BreachRefusedError,
        BreachWatcher,
    )

    fallback = tmp_path.parent / "control" / "breach.json"
    watcher = BreachWatcher(tmp_path, fallback_path=fallback)
    from daecore import _atomic_file
    original_write = _atomic_file.publish_bytes

    def refuse_sentinel(path: Path, *args, **kwargs):
        if path.name == ".breach_active":
            raise PermissionError("sentinel is unwritable")
        return original_write(path, *args, **kwargs)

    with patch("daecore._atomic_file.publish_bytes", refuse_sentinel):
        with pytest.raises(PermissionError, match="sentinel is unwritable"):
            watcher.record_integrity_failure("assurance_integrity_failed")

    replacement = BreachWatcher(tmp_path)
    assert replacement.current_state().active is True
    with pytest.raises(BreachRefusedError):
        replacement.assert_recall_allowed()

    assert fallback.is_file()
    with _VOLATILE_BREACH_LOCK:
        _VOLATILE_BREACHES.pop(watcher._volatile_key(), None)
    restarted = BreachWatcher(tmp_path, fallback_path=fallback)
    assert restarted.current_state().active is True
    with pytest.raises(BreachRefusedError):
        restarted.assert_recall_allowed()

    assert restarted.clear_verified_recovery().active is False
    assert not fallback.exists()
    restarted.assert_recall_allowed()


def test_page_integrity_failure_opens_breach(tmp_path: Path) -> None:
    from daecore.assurance.integrity.breach import BreachKind, BreachWatcher

    state = BreachWatcher(tmp_path).record_page_integrity_failure(
        "storage_breach_detected",
    )

    assert state.kind == BreachKind.PAGE_CHECKSUM_MISMATCH
    assert state.detail == "storage_breach_detected"


def test_active_breach_refuses_recall_with_public_repair_command(tmp_path: Path) -> None:
    from daecore.assurance.integrity.breach import BreachRefusedError

    watcher, _ = _seed_breach(tmp_path)
    with pytest.raises(BreachRefusedError, match=r"daecore doctor"):
        watcher.assert_recall_allowed()


def test_trusted_restore_clears_only_after_the_restored_ledger_verifies(
    tmp_path: Path,
) -> None:
    store, ledger, watcher, owner = _recoverable_owner(tmp_path)
    observed_heads: list[int] = []
    original_unlink = Path.unlink

    def observe_unlink(path: Path, *args, **kwargs):
        observed_heads.append(ledger.verify_integrity().sequence)
        return original_unlink(path, *args, **kwargs)

    try:
        with patch("pathlib.Path.unlink", observe_unlink):
            proof = owner.clear_after_trusted_restore()

        assert observed_heads == [1]
        assert proof.ok
        assert watcher.current_state().active is False
        assert len(ledger.events()) == 1
    finally:
        store.close()


def test_restored_ledger_with_an_open_breach_keeps_the_sentinel(
    tmp_path: Path,
) -> None:
    from daecore.assurance.events import AssuranceEventType

    store, ledger, watcher, owner = _recoverable_owner(tmp_path)
    try:
        ledger.append(
            AssuranceEventType.BREACH_OPENED,
            {
                "issue_key": "integrity.breach",
                "state": "open",
                "reason_code": "breach_active",
                "evidence_digest": "e" * 64,
            },
            correlation_id="breach-test",
        )

        proof = owner.clear_after_trusted_restore()

        assert not proof.ok
        assert proof.reason_code == "breach_active"
        assert watcher.current_state().active is True
    finally:
        store.close()


def test_failed_trusted_restore_clear_remains_loud_and_retry_is_idempotent(
    tmp_path: Path,
) -> None:
    from daecore.assurance.integrity.breach import BREACH_SENTINEL_FILENAME

    store, ledger, watcher, owner = _recoverable_owner(tmp_path)
    original_unlink = Path.unlink

    def blocked_unlink(path: Path, *args, **kwargs):
        if path.name == BREACH_SENTINEL_FILENAME:
            raise PermissionError("held by another process")
        return original_unlink(path, *args, **kwargs)

    try:
        with patch("pathlib.Path.unlink", blocked_unlink):
            with pytest.raises(RuntimeError, match="trusted restore"):
                owner.clear_after_trusted_restore()
        assert watcher.current_state().active is True

        assert owner.clear_after_trusted_restore().ok
        assert watcher.current_state().active is False
        assert len(ledger.events()) == 1
        ledger.verify_integrity()
    finally:
        store.close()


def test_trusted_restore_clear_is_a_noop_when_the_sentinel_is_absent(
    tmp_path: Path,
) -> None:
    store, ledger, watcher, owner = _recoverable_owner(tmp_path)
    watcher.sentinel_path.unlink()
    try:
        proof = owner.clear_after_trusted_restore()
        assert proof.ok
        assert watcher.current_state().active is False
        assert len(ledger.events()) == 1
    finally:
        store.close()
