from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.daemon.maintenance import verification as verification_module
from daecore.daemon.maintenance.manifest import InstallationIdentity
from daecore.daemon.maintenance.verification import (
    MaintenanceVerificationError,
    installation_identity_sha256,
    verify_reopen_state,
)


def _identity(seed: str = "a", *, captured_at: str = "2026-07-17T12:00:00Z"):
    return InstallationIdentity(
        runtime_fingerprint=seed * 32,
        store_semantic_sha256=seed * 64,
        store_schema_version="8",
        store_record_count=12,
        projection_outbox_count=2,
        projection_outbox_max_seq=19,
        index_generation=7,
        index_pointer_sha256=seed * 64,
        index_semantic_sha256=seed * 64,
        index_schema_version="13.1",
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
        lambda _config: selected,
    )
    monkeypatch.setattr(
        verification_module,
        "detect_convergence_drift",
        lambda _config: (),
    )

    result = verify_reopen_state(
        SimpleNamespace(),
        expected_identity_sha256=installation_identity_sha256(selected),
        operation_verification_sha256="c" * 64,
    )

    assert result.selected_identity == selected
    assert result.selected_identity_sha256 == installation_identity_sha256(selected)
    assert result.operation_verification_sha256 == "c" * 64
    assert result.convergence_drift == ()
    assert len(result.verification_sha256) == 64


def test_verify_reopen_rejects_selected_identity_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        verification_module,
        "capture_installation_identity",
        lambda _config: _identity("b"),
    )

    with pytest.raises(MaintenanceVerificationError, match="identity mismatch"):
        verify_reopen_state(
            SimpleNamespace(),
            expected_identity_sha256=installation_identity_sha256(_identity("c")),
            operation_verification_sha256="d" * 64,
        )


def test_verify_reopen_rejects_convergence_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _identity("b")
    monkeypatch.setattr(
        verification_module,
        "capture_installation_identity",
        lambda _config: selected,
    )
    monkeypatch.setattr(
        verification_module,
        "detect_convergence_drift",
        lambda _config: ("classifier",),
    )

    with pytest.raises(MaintenanceVerificationError, match="classifier"):
        verify_reopen_state(
            SimpleNamespace(),
            expected_identity_sha256=installation_identity_sha256(selected),
            operation_verification_sha256="d" * 64,
        )
