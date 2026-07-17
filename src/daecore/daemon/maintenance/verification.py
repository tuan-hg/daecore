"""Exact reopen verification for installation maintenance."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from daecore.daemon.maintenance.identity import capture_installation_identity
from daecore.daemon.maintenance.intent import _canonical_bytes, _is_lower_hex
from daecore.daemon.maintenance.manifest import InstallationIdentity


class MaintenanceVerificationError(RuntimeError):
    """The selected installation state is not safe to reopen."""


def _is_sha256(value: object) -> bool:
    return _is_lower_hex(value, 64)


def installation_identity_sha256(identity: InstallationIdentity) -> str:
    """Hash stable identity fields while excluding the observation time."""
    fields = identity.as_dict()
    fields.pop("captured_at")
    return hashlib.sha256(_canonical_bytes(fields)).hexdigest()


def detect_convergence_drift(config: Any) -> tuple[str, ...]:
    """Return the live, read-only reconciliation plan without executing it."""
    from daecore.cli.reconcile_commands import (
        _eligible_rules,
        _package_fingerprints,
        _stored_fingerprints_for,
    )
    from daecore.cli.update_reconcile import plan_reconciliations

    rules = _eligible_rules(config)
    if not rules:
        return ()
    stored = _stored_fingerprints_for(config)
    package = _package_fingerprints(rules, config)
    planned = plan_reconciliations(stored, package, rules=rules)
    return tuple(rule.name for rule in planned)


@dataclass(frozen=True)
class MaintenanceVerification:
    selected_identity: InstallationIdentity
    selected_identity_sha256: str
    operation_verification_sha256: str
    convergence_drift: tuple[str, ...]
    verification_sha256: str


def verify_reopen_state(
    config: Any,
    *,
    expected_identity_sha256: str,
    operation_verification_sha256: str,
) -> MaintenanceVerification:
    """Prove selected identity and clean convergence, then bind the evidence."""
    if not _is_sha256(expected_identity_sha256):
        raise MaintenanceVerificationError(
            "expected installation identity must be an exact SHA-256 digest"
        )
    if not _is_sha256(operation_verification_sha256):
        raise MaintenanceVerificationError(
            "operation verification must be an exact SHA-256 digest"
        )
    selected = capture_installation_identity(config)
    selected_sha256 = installation_identity_sha256(selected)
    if selected_sha256 != expected_identity_sha256:
        raise MaintenanceVerificationError(
            "selected installation identity mismatch"
        )
    drift = detect_convergence_drift(config)
    if drift:
        raise MaintenanceVerificationError(
            "selected installation still requires convergence: " + ", ".join(drift)
        )
    fields = {
        "schema_version": 1,
        "selected_identity_sha256": selected_sha256,
        "operation_verification_sha256": operation_verification_sha256,
        "convergence_drift": list(drift),
    }
    return MaintenanceVerification(
        selected_identity=selected,
        selected_identity_sha256=selected_sha256,
        operation_verification_sha256=operation_verification_sha256,
        convergence_drift=drift,
        verification_sha256=hashlib.sha256(_canonical_bytes(fields)).hexdigest(),
    )


__all__ = [
    "MaintenanceVerification",
    "MaintenanceVerificationError",
    "detect_convergence_drift",
    "installation_identity_sha256",
    "verify_reopen_state",
]
