"""Fail-closed breach sentinel and governed acknowledgement tests."""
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


@pytest.mark.parametrize("raises", [False, True])
def test_page_integrity_failure_opens_breach(tmp_path: Path, raises: bool) -> None:
    from daecore.assurance.integrity.breach import BreachKind, BreachWatcher

    def verifier(_connection):
        if raises:
            raise RuntimeError("cipher check failed")
        return False

    state = BreachWatcher(tmp_path).check_page_checksum(
        None,
        verifier=verifier,
        affected_path="store.enc",
    )

    assert state.kind == BreachKind.PAGE_CHECKSUM_MISMATCH
    assert state.affected_paths == ("store.enc",)


def test_active_breach_refuses_recall_with_public_repair_command(tmp_path: Path) -> None:
    from daecore.assurance.integrity.breach import BreachRefusedError

    watcher, _ = _seed_breach(tmp_path)
    with pytest.raises(BreachRefusedError, match=r"daecore doctor --fix"):
        watcher.assert_recall_allowed()


def test_acknowledgement_is_durable_before_sentinel_is_cleared(tmp_path: Path) -> None:
    from daecore.assurance.events import AssuranceEventType

    watcher, previous = _seed_breach(tmp_path)
    store, ledger = _open_ledger(tmp_path)
    observed_event_counts: list[int] = []
    original_unlink = Path.unlink

    def observe_unlink(path: Path, *args, **kwargs):
        observed_event_counts.append(len(ledger.events()))
        return original_unlink(path, *args, **kwargs)

    try:
        with patch("pathlib.Path.unlink", observe_unlink):
            acknowledged = watcher.acknowledge_assurance(ledger=ledger)

        assert observed_event_counts == [1]
        assert acknowledged.active is False
        assert acknowledged.kind == previous.kind
        assert watcher.current_state().active is False
        events = ledger.events()
        assert [event.event_type for event in events] == [
            AssuranceEventType.BREACH_ACKNOWLEDGED
        ]
        assert events[0].payload["reason_code"] == "operator_reviewed"
        ledger.verify_integrity()
    finally:
        store.close()


def test_failed_sentinel_clear_remains_loud_and_retry_is_idempotent(tmp_path: Path) -> None:
    from daecore.assurance.integrity.breach import BREACH_SENTINEL_FILENAME

    watcher, _ = _seed_breach(tmp_path)
    store, ledger = _open_ledger(tmp_path)
    original_unlink = Path.unlink

    def blocked_unlink(path: Path, *args, **kwargs):
        if path.name == BREACH_SENTINEL_FILENAME:
            raise PermissionError("held by another process")
        return original_unlink(path, *args, **kwargs)

    try:
        with patch("pathlib.Path.unlink", blocked_unlink):
            with pytest.raises(RuntimeError, match="sentinel remains active"):
                watcher.acknowledge_assurance(ledger=ledger)
        assert watcher.current_state().active is True

        watcher.acknowledge_assurance(ledger=ledger)
        assert watcher.current_state().active is False
        assert len(ledger.events()) == 1
        ledger.verify_integrity()
    finally:
        store.close()


def test_acknowledgement_is_a_noop_when_both_states_are_healthy(tmp_path: Path) -> None:
    from daecore.assurance.integrity.breach import BreachWatcher

    store, ledger = _open_ledger(tmp_path)
    try:
        state = BreachWatcher(tmp_path).acknowledge_assurance(ledger=ledger)
        assert state.active is False
        assert not ledger.events()
    finally:
        store.close()
