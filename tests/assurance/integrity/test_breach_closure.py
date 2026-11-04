"""A page-check breach lasts only while the page check keeps failing.

A breach refuses every read, so a false one must end without costing the user their
data, and a real one must never end this way.
"""
from __future__ import annotations

import threading

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")

STORAGE_HEALTH = "storage.integrity-signals.health"


def _result(reason="storage_integrity_verified", verdict="pass"):
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    return ProviderResult(ObservationVerdict(verdict), "f" * 64, reason_code=reason)


def _owner(tmp_path, pages_intact, *, signed=True):
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.proof import AssuranceIntegrityOwner
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        write_signed_checkpoint,
    )
    from daecore.storage.meta_store import open_meta_store

    master_key = b"p" * 32
    store = open_meta_store(tmp_path, master_key)
    ledger = store.assurance_ledger()
    ledger.append(
        AssuranceEventType.DECISION_COMMITTED,
        {"decision_kind": "integrity-test", "outcome": "accepted"},
        correlation_id="integrity-test",
    )
    if signed:
        write_signed_checkpoint(
            meta_store=store,
            ledger=ledger,
            signing_seed=derive_signing_seed(master_key),
            checkpoint_id="ckpt-integrity-test",
        )
    owner = AssuranceIntegrityOwner(
        home=tmp_path,
        ledger=ledger,
        meta_store=store,
        master_key=master_key,
        pages_intact=pages_intact,
    )
    return store, ledger, owner


def _open_page_breach(owner) -> None:
    owner.reconcile_observation(
        health_id=STORAGE_HEALTH,
        result=_result("storage_breach_detected", "fail"),
    )
    assert owner.watcher.current_state().active


def _next_pass(owner, reason="breach_active") -> None:
    owner.reconcile_observation(
        health_id=STORAGE_HEALTH,
        result=_result(reason, "fail" if reason == "breach_active" else "pass"),
    )


def _breach_events(ledger) -> list[str]:
    _head, _projection, events = ledger.verify_projection_consistency_boundary()
    return [event.event_type.value for event in events if event.event_type.value.startswith("breach.")]


@pytest.mark.parametrize("reason", ["breach_active", "storage_integrity_verified"])
def test_a_breach_a_complete_check_disproves_ends_and_stays_on_the_record(tmp_path, reason) -> None:
    store, ledger, owner = _owner(tmp_path, lambda: True)
    try:
        _open_page_breach(owner)

        _next_pass(owner, reason)

        assert owner.watcher.current_state().active is False
        assert not (tmp_path / ".breach_active").exists()
        assert ledger.has_active_breach() is False
        assert _breach_events(ledger) == ["breach.opened", "breach.closed"]
        proof = owner.prove_consistency()
        assert proof.ok, proof.reason_code
    finally:
        store.close()


def test_a_marker_the_ledger_never_recorded_also_ends(tmp_path) -> None:
    store, ledger, owner = _owner(tmp_path, lambda: True)
    try:
        owner.watcher.record_page_integrity_failure("storage_breach_detected")

        _next_pass(owner, "storage_integrity_verified")

        assert owner.watcher.current_state().active is False
        assert _breach_events(ledger) == []
    finally:
        store.close()


def test_damage_that_is_still_there_keeps_the_breach_open(tmp_path) -> None:
    store, ledger, owner = _owner(tmp_path, lambda: False)
    try:
        _open_page_breach(owner)

        _next_pass(owner)

        assert owner.watcher.current_state().active is True
        assert ledger.has_active_breach() is True
        assert _breach_events(ledger) == ["breach.opened"]
    finally:
        store.close()


def test_a_ledger_that_cannot_prove_itself_keeps_the_breach_open(tmp_path) -> None:
    store, ledger, owner = _owner(tmp_path, lambda: True, signed=False)
    try:
        _open_page_breach(owner)

        _next_pass(owner)

        assert owner.watcher.current_state().active is True
        assert ledger.has_active_breach() is True
    finally:
        store.close()


def test_a_ledger_breach_never_ends_this_way(tmp_path) -> None:
    consulted = []
    store, ledger, owner = _owner(tmp_path, lambda: consulted.append(True) or True)
    try:
        owner.reconcile_observation(
            health_id="monitoring.repair.health",
            result=_result("assurance_integrity_failed", "fail"),
        )

        _next_pass(owner)
        _next_pass(owner, "storage_integrity_verified")

        assert owner.watcher.current_state().active is True
        assert ledger.has_active_breach() is True
        assert consulted == []
    finally:
        store.close()


def test_a_check_that_fails_again_is_no_reason_to_close(tmp_path) -> None:
    consulted = []
    store, ledger, owner = _owner(tmp_path, lambda: consulted.append(True) or True)
    try:
        _open_page_breach(owner)

        _open_page_breach(owner)

        assert consulted == []
        assert _breach_events(ledger) == ["breach.opened"]
    finally:
        store.close()


def test_an_owner_without_the_page_proof_closes_nothing(tmp_path) -> None:
    """Doctor and restore build their owner without it, so Doctor can never repair a gate."""
    store, ledger, owner = _owner(tmp_path, None)
    try:
        _open_page_breach(owner)

        _next_pass(owner)

        assert owner.watcher.current_state().active is True
        assert ledger.has_active_breach() is True
    finally:
        store.close()


def test_a_proof_that_fails_to_run_leaves_the_gate_and_the_monitor_alone(tmp_path) -> None:
    def unavailable():
        raise OSError("store is unavailable")

    store, ledger, owner = _owner(tmp_path, unavailable)
    try:
        _open_page_breach(owner)

        _next_pass(owner)

        assert owner.watcher.current_state().active is True
        assert ledger.has_active_breach() is True
    finally:
        store.close()


def test_a_crash_between_the_ledger_and_the_marker_finishes_on_the_next_pass(tmp_path, monkeypatch) -> None:
    store, ledger, owner = _owner(tmp_path, lambda: True)
    try:
        _open_page_breach(owner)
        with monkeypatch.context() as crash:
            def interrupted():
                raise RuntimeError("process ended here")

            crash.setattr(owner.watcher, "clear_verified_recovery", interrupted)
            _next_pass(owner)
        assert owner.watcher.current_state().active is True
        assert ledger.has_active_breach() is False

        _next_pass(owner, "storage_integrity_verified")

        assert owner.watcher.current_state().active is False
        assert _breach_events(ledger) == ["breach.opened", "breach.closed"]
    finally:
        store.close()


def test_a_marker_that_changed_and_would_not_go_still_ends_with_the_record(tmp_path, monkeypatch) -> None:
    """A repeat detection renames the gate while the record keeps its first name."""
    store, ledger, owner = _owner(tmp_path, lambda: True)
    try:
        _open_page_breach(owner)
        first = owner.watcher.current_state().detected_at
        threading.Event().wait(0.01)
        _open_page_breach(owner)
        assert owner.watcher.current_state().detected_at != first
        with monkeypatch.context() as held:
            def still_held():
                raise RuntimeError("another process has the marker open")

            held.setattr(owner.watcher, "clear_verified_recovery", still_held)
            _next_pass(owner)
        assert owner.watcher.current_state().active is True

        _next_pass(owner)

        assert owner.watcher.current_state().active is False
        assert ledger.has_active_breach() is False
        assert _breach_events(ledger) == ["breach.opened", "breach.closed", "breach.opened", "breach.closed"]
        assert owner.prove_consistency().ok
    finally:
        store.close()


def _restored_open_record(owner) -> None:
    """What restoring a checkpoint taken during a breach leaves: the record, and no gate."""
    _open_page_breach(owner)
    owner.watcher.clear_verified_recovery()
    assert owner.watcher.current_state().active is False


def test_a_record_a_restored_checkpoint_brought_back_ends(tmp_path) -> None:
    store, ledger, owner = _owner(tmp_path, lambda: True)
    try:
        _restored_open_record(owner)

        _next_pass(owner)

        assert ledger.has_active_breach() is False
        assert _breach_events(ledger) == ["breach.opened", "breach.closed"]
        assert owner.prove_consistency().ok
    finally:
        store.close()


@pytest.mark.parametrize("signed, pages", [(True, False), (False, True)])
def test_a_restored_record_stays_until_the_proof_holds(tmp_path, signed, pages) -> None:
    store, ledger, owner = _owner(tmp_path, lambda: pages, signed=signed)
    try:
        _restored_open_record(owner)

        _next_pass(owner)

        assert ledger.has_active_breach() is True
        assert _breach_events(ledger) == ["breach.opened"]
    finally:
        store.close()


def test_a_healthy_home_never_asks_for_the_page_proof(tmp_path) -> None:
    consulted = []
    store, ledger, owner = _owner(tmp_path, lambda: consulted.append(True) or True)
    try:
        _next_pass(owner, "storage_integrity_verified")

        assert consulted == []
        assert _breach_events(ledger) == []
    finally:
        store.close()


def test_real_damage_found_later_opens_a_new_breach(tmp_path) -> None:
    store, ledger, owner = _owner(tmp_path, lambda: True)
    try:
        _open_page_breach(owner)
        _next_pass(owner)

        _open_page_breach(owner)

        assert ledger.has_active_breach() is True
        assert _breach_events(ledger) == ["breach.opened", "breach.closed", "breach.opened"]
        assert owner.prove_consistency().reason_code == "breach_active"
    finally:
        store.close()


def test_a_closing_event_must_say_it_closed(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType

    store, ledger, _owner_instance = _owner(tmp_path, lambda: True)
    try:
        with pytest.raises(ValueError, match="state must be closed"):
            ledger.append(
                AssuranceEventType.BREACH_CLOSED,
                {"issue_key": "integrity.breach", "state": "open"},
                correlation_id="BR-test",
            )
    finally:
        store.close()
