"""Exact reopen verification for installation maintenance."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from daecore.daemon.maintenance.identity import capture_installation_identity
from daecore.daemon.maintenance.records import InstallationIdentity
from daecore.digests import is_sha256
from daecore.relay_support.protocol import canonical_json_bytes as _canonical_bytes


class MaintenanceVerificationError(RuntimeError):
    """The selected installation state is not safe to reopen."""


def installation_identity_sha256(identity: InstallationIdentity) -> str:
    """Hash stable identity fields while excluding the observation time."""
    return identity_fields_sha256(identity.as_dict())


def identity_fields_sha256(identity: Mapping[str, Any]) -> str:
    """Hash a stored identity's stable fields, whichever release added them."""
    return hashlib.sha256(_canonical_bytes({k: v for k, v in identity.items() if k != "captured_at"})).hexdigest()


def operation_evidence_sha256(fields: Mapping[str, Any]) -> str:
    """Hash a domain-owned verification receipt for manifest binding."""
    return hashlib.sha256(_canonical_bytes(dict(fields))).hexdigest()


@dataclass(frozen=True)
class MaintenanceVerification:
    selected_identity: InstallationIdentity
    selected_identity_sha256: str
    operation_verification_sha256: str
    verification_sha256: str


def verification_digest(selected_identity_sha256: str, operation_verification_sha256: str) -> str:
    """Bind the selected installation to the domain's verification evidence."""
    fields = {
        "schema_version": 1,
        "selected_identity_sha256": selected_identity_sha256,
        "operation_verification_sha256": operation_verification_sha256,
    }
    return hashlib.sha256(_canonical_bytes(fields)).hexdigest()


def verify_reopen_state(
    config: Any,
    *,
    expected_identity_sha256: str | None = None,
    select_captured: bool = False,
    operation_verification_sha256: str,
    entry_identity: InstallationIdentity | None = None,
) -> MaintenanceVerification:
    """Prove the selected identity and bind operation-owned evidence.

    ``select_captured`` selects the identity captured here instead of
    comparing it with an expected digest: an operation whose result is
    whatever it just produced has no earlier capture to compare, and taking
    one only to compare it with this one would read every store twice. A
    missing expected digest without it still refuses.
    """
    if select_captured:
        if expected_identity_sha256 is not None:
            raise MaintenanceVerificationError(
                "a captured identity is selected, so no expected identity may be given"
            )
    elif not is_sha256(expected_identity_sha256):
        raise MaintenanceVerificationError(
            "expected installation identity must be an exact SHA-256 digest"
        )
    if not is_sha256(operation_verification_sha256):
        raise MaintenanceVerificationError("operation verification must be an exact SHA-256 digest")
    selected = capture_installation_identity(config)
    selected_sha256 = installation_identity_sha256(selected)
    if not select_captured and selected_sha256 != expected_identity_sha256:
        changed = ''
        if (
            entry_identity is not None
            and installation_identity_sha256(entry_identity)
            == expected_identity_sha256
        ):
            expected_fields = entry_identity.as_dict()
            selected_fields = selected.as_dict()
            names = sorted(
                name
                for name, value in expected_fields.items()
                if name != 'captured_at' and selected_fields.get(name) != value
            )
            if names:
                changed = f" (changed fields: {', '.join(names)})"
        raise MaintenanceVerificationError(
            f"selected installation identity mismatch{changed}"
        )
    if entry_identity is not None:
        # A raw byte hash proves only stability, never health or availability.
        # A candidate may remain in the same degraded state observed at entry
        # so a repair verb can restore byte-identical evidence. It may also
        # improve from degraded to readable. It may not newly become either
        # unreadable (corruption-shaped) or locked (key-plane-unavailable),
        # because that would present operation-induced degradation as a
        # verified reopen.
        for surface, selected_schema, entry_schema in (
            (
                "store",
                selected.store_schema_version,
                entry_identity.store_schema_version,
            ),
            (
                "index",
                selected.index_schema_version,
                entry_identity.index_schema_version,
            ),
        ):
            if selected_schema in {"unreadable", "locked"} and entry_schema != selected_schema:
                raise MaintenanceVerificationError(
                    f"maintenance left the {surface} {selected_schema} although "
                    f"it was {entry_schema or 'absent'} at entry; refusing to "
                    "present a raw byte hash as a verified reopen"
                )
    return MaintenanceVerification(
        selected_identity=selected,
        selected_identity_sha256=selected_sha256,
        operation_verification_sha256=operation_verification_sha256,
        verification_sha256=verification_digest(selected_sha256, operation_verification_sha256),
    )


__all__ = [
    "MaintenanceVerification",
    "MaintenanceVerificationError",
    "identity_fields_sha256",
    "installation_identity_sha256",
    "operation_evidence_sha256",
    "verify_reopen_state",
    "verification_digest",
]
