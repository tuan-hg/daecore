"""EncryptionReconciler wrapper over encrypted-store doctor findings.

The encrypted-store checks provide the SQLCipher per-page checksum
probe, key-blob integrity check, and the :class:`DoctorFinding` /
:class:`EncStoreFailure` payloads under :mod:`daecore.doctor.signals`.
This reconciler is the thin wrapper: read the page-checksum probe
verdict and F-encstore-* failure findings; emit typed
:class:`ReconcilerEvaluation` with ``reconciler_id`` for APT
consumption + cross-reconciler Bus coordination.

Drift-detection logic itself lives in the encrypted-store checks; this
module only handles the typed-event surface.
"""
from __future__ import annotations

from typing import Any

from daecore.archon.reconcilers._base import (
    ReconcilerBase,
    ReconcilerCadence,
    ReconcilerEvaluation,
    ReconcilerState,
)


class EncryptionReconciler(ReconcilerBase):
    reconciler_id = 'EncryptionReconciler'
    catalog_categories = ('storage_crypto', 'encrypted_canonical_storage')
    cadence = ReconcilerCadence.EVENT_DRIVEN

    def __init__(
        self,
        *,
        ecs_findings_supplier: Any | None = None,
    ):
        # ``ecs_findings_supplier`` is a zero-arg callable that returns
        # the current list of F-encstore-* findings (e.g.,
        # ``functools.partial(run_ecs_checks, home=.)`` in production).
        # Tests pass a stub.
        self._supplier = ecs_findings_supplier

    def set_supplier(self, supplier: Any) -> None:
        self._supplier = supplier

    def evaluate(self) -> ReconcilerEvaluation:
        if self._supplier is None:
            return self._evaluation(
                ReconcilerState.NOT_OBSERVING,
                detail='no encrypted-store findings supplier wired; not observing',
            )
        findings = self._supplier() or []
        # Classify findings by their status / payload.failure_mode shape.
        breach: list[dict[str, Any]] = []
        external: list[dict[str, Any]] = []
        drift: list[dict[str, Any]] = []
        for f in findings:
            status = getattr(f, 'status', None) or (f.get('status') if isinstance(f, dict) else None)
            name = getattr(f, 'name', None) or (f.get('name') if isinstance(f, dict) else None)
            payload = getattr(f, 'payload', None) or (f.get('payload') if isinstance(f, dict) else None)
            failure_mode = None
            if payload is not None:
                failure_mode = getattr(payload, 'failure_mode', None) or (
                    payload.get('failure_mode') if isinstance(payload, dict) else None
                )
            entry = {'name': name, 'status': str(status), 'failure_mode': failure_mode}
            # Page checksum mismatch → breach.
            if failure_mode == 'page_checksum_mismatch':
                breach.append(entry)
                continue
            # Hardware-level: keychain unreachable / TPM unavailable.
            if failure_mode in {
                'keychain_unreachable_at_startup',
                'tpm_unavailable_after_opt_in',
                'machine_derived_tier_refused',
            }:
                external.append(entry)
                continue
            # Non-breach, non-external failure → drift candidate. Doctor
            # findings carry the severity vocabulary (ACTIVATION loud,
            # WARN advisory); bare 'FAIL' stays accepted for raw suppliers.
            if status and str(status).upper() in {'FAIL', 'ACTIVATION', 'WARN'}:
                drift.append(entry)
        if breach:
            return self._evaluation(
                ReconcilerState.BREACH_SIGNAL,
                drift_evidence={'breach_findings': breach},
                detail='SQLCipher page-checksum mismatch reported by encrypted-store probe',
            )
        if external:
            return self._evaluation(
                ReconcilerState.REPAIR_BLOCKED_EXTERNAL,
                drift_evidence={'external_findings': external},
                detail='encrypted-store checks report keystore/TPM unavailability; operator action required',
            )
        if drift:
            return self._evaluation(
                ReconcilerState.DRIFT_DETECTED,
                drift_evidence={'findings': drift},
                detail='encrypted-store checks surfaced non-breach FAIL findings',
            )
        return self._evaluation(ReconcilerState.IN_SYNC)


__all__ = ['EncryptionReconciler']
