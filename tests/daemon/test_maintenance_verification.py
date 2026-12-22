from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon.maintenance import verification as verification_module
from daecore.daemon.maintenance.records import InstallationIdentity
from daecore.daemon.maintenance.verification import (
    MaintenanceVerificationError,
    installation_identity_sha256,
    verify_reopen_state,
)
from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.storage.index.schema import SCHEMA_VERSION


def _identity(seed: str = "a", *, captured_at: str = "2026-07-17T12:00:00Z"):
    return InstallationIdentity(
        runtime_fingerprint=seed * 32,
        store_semantic_sha256=seed * 64,
        store_schema_version=str(ENCRYPTED_SCHEMA_VERSION),
        store_record_count=12,
        projection_outbox_count=2,
        projection_outbox_max_seq=19,
        index_generation=7,
        index_pointer_sha256=seed * 64,
        index_semantic_sha256=seed * 64,
        index_schema_version=str(SCHEMA_VERSION),
        index_config_hash=seed * 16,
        index_chunk_count=120,
        source_indexed_at_micro="1784300000.25",
        config_sha256=seed * 64,
        config_index_signature=seed * 16,
        captured_at=captured_at,
    )


def test_identity_digest_ignores_capture_time_but_not_state() -> None:
    first = _identity(captured_at="2026-07-17T12:00:00Z")
    later = _identity(captured_at="2026-07-17T12:01:00Z")

    assert installation_identity_sha256(first) == installation_identity_sha256(later)
    assert installation_identity_sha256(first) != installation_identity_sha256(_identity("b"))


def test_verify_reopen_binds_selected_identity_operation_evidence_and_clean_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _identity("b")
    monkeypatch.setattr(
        verification_module,
        "capture_installation_identity",
        lambda _config, **_: selected,
    )
    result = verify_reopen_state(
        SimpleNamespace(),
        expected_identity_sha256=installation_identity_sha256(selected),
        operation_verification_sha256="c" * 64,
    )

    assert result.selected_identity == selected
    assert result.selected_identity_sha256 == installation_identity_sha256(selected)
    assert result.operation_verification_sha256 == "c" * 64
    assert len(result.verification_sha256) == 64


def test_verify_reopen_rejects_selected_identity_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = _identity('c')
    monkeypatch.setattr(
        verification_module,
        "capture_installation_identity",
        lambda _config, **_: _identity("b"),
    )

    with pytest.raises(
        MaintenanceVerificationError,
        match='identity mismatch.*runtime_fingerprint',
    ):
        verify_reopen_state(
            SimpleNamespace(),
            expected_identity_sha256=installation_identity_sha256(expected),
            operation_verification_sha256="d" * 64,
            entry_identity=expected,
        )


def test_verifying_the_current_state_captures_it_once_and_keeps_the_entry_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captures = []
    selected = _identity("b")

    def capture(_config, **_):
        captures.append(True)
        return selected

    monkeypatch.setattr(verification_module, "capture_installation_identity", capture)
    result = verify_reopen_state(
        SimpleNamespace(),
        select_captured=True,
        operation_verification_sha256="c" * 64,
        entry_identity=_identity("a"),
    )
    assert result.selected_identity == selected and captures == [True]
    # Selecting what is there now never excuses a surface the operation broke.
    monkeypatch.setattr(
        verification_module, "capture_installation_identity",
        lambda _config, **_: _unreadable(selected, surface="store"),
    )
    with pytest.raises(MaintenanceVerificationError, match="unreadable"):
        verify_reopen_state(
            SimpleNamespace(),
            select_captured=True,
            operation_verification_sha256="c" * 64,
            entry_identity=_identity("a"),
        )


@pytest.mark.parametrize("expected", [None, "c" * 64])
def test_an_expected_identity_is_required_unless_the_capture_is_selected(monkeypatch, expected) -> None:
    monkeypatch.setattr(
        verification_module, "capture_installation_identity",
        lambda _config, **_: pytest.fail("a refused request must not read the stores"),
    )
    with pytest.raises(MaintenanceVerificationError, match="expected"):
        verify_reopen_state(
            SimpleNamespace(),
            expected_identity_sha256=expected,
            # A lost digest stays a refusal; only an explicit selection skips the comparison.
            select_captured=expected is not None,
            operation_verification_sha256="c" * 64,
        )


def test_reopen_verification_does_not_depend_on_cli_reconciliation() -> None:
    source = Path(verification_module.__file__).read_text(encoding="utf-8")

    assert "daecore.cli" not in source


def _unreadable(identity: InstallationIdentity, *, surface: str):
    from dataclasses import replace

    if surface == "store":
        return replace(identity, store_schema_version="unreadable")
    return replace(identity, index_schema_version="unreadable")


@pytest.mark.parametrize("surface", ["store", "index"])
def test_verify_reopen_refuses_a_surface_the_operation_left_unreadable(
    monkeypatch: pytest.MonkeyPatch,
    surface: str,
) -> None:
    """A raw byte hash proves stability, not health: when entry was readable,
    an unreadable reopen candidate is operation-induced degradation and must
    fail closed instead of presenting itself as a verified reopen."""
    selected = _unreadable(_identity("b"), surface=surface)
    monkeypatch.setattr(
        verification_module,
        "capture_installation_identity",
        lambda _config, **_: selected,
    )

    with pytest.raises(MaintenanceVerificationError, match="unreadable"):
        verify_reopen_state(
            SimpleNamespace(),
            expected_identity_sha256=installation_identity_sha256(selected),
            operation_verification_sha256="c" * 64,
            entry_identity=_identity("a"),
        )


@pytest.mark.parametrize("surface", ["store", "index"])
def test_verify_reopen_refuses_a_surface_that_became_locked(
    monkeypatch: pytest.MonkeyPatch,
    surface: str,
) -> None:
    """A newly unavailable key plane is still an availability regression.

    The bytes may be healthy, but maintenance cannot claim a verified reopen
    when a surface that was readable at entry can no longer be opened.
    """
    from dataclasses import replace

    selected = (
        replace(_identity("b"), store_schema_version="locked")
        if surface == "store"
        else replace(_identity("b"), index_schema_version="locked")
    )
    monkeypatch.setattr(
        verification_module,
        "capture_installation_identity",
        lambda _config, **_: selected,
    )

    with pytest.raises(MaintenanceVerificationError, match="locked"):
        verify_reopen_state(
            SimpleNamespace(),
            expected_identity_sha256=installation_identity_sha256(selected),
            operation_verification_sha256="c" * 64,
            entry_identity=_identity("a"),
        )


@pytest.mark.parametrize("surface", ["store", "index"])
def test_verify_reopen_allows_byte_stability_when_entry_was_locked(
    monkeypatch: pytest.MonkeyPatch,
    surface: str,
) -> None:
    from dataclasses import replace

    entry = (
        replace(_identity("a"), store_schema_version="locked")
        if surface == "store"
        else replace(_identity("a"), index_schema_version="locked")
    )
    selected = (
        replace(_identity("b"), store_schema_version="locked")
        if surface == "store"
        else replace(_identity("b"), index_schema_version="locked")
    )
    monkeypatch.setattr(
        verification_module,
        "capture_installation_identity",
        lambda _config, **_: selected,
    )

    result = verify_reopen_state(
        SimpleNamespace(),
        expected_identity_sha256=installation_identity_sha256(selected),
        operation_verification_sha256="c" * 64,
        entry_identity=entry,
    )

    assert result.selected_identity == selected


@pytest.mark.parametrize("surface", ["store", "index"])
def test_verify_reopen_allows_byte_stability_when_entry_was_unreadable(
    monkeypatch: pytest.MonkeyPatch,
    surface: str,
) -> None:
    """When the surface was already unreadable at entry, byte-identical
    restoration is the strongest provable claim — refusing here would strand
    exactly the repair verbs maintenance exists for."""
    selected = _unreadable(_identity("b"), surface=surface)
    monkeypatch.setattr(
        verification_module,
        "capture_installation_identity",
        lambda _config, **_: selected,
    )

    result = verify_reopen_state(
        SimpleNamespace(),
        expected_identity_sha256=installation_identity_sha256(selected),
        operation_verification_sha256="c" * 64,
        entry_identity=_unreadable(_identity("a"), surface=surface),
    )

    assert result.selected_identity == selected
