"""Feature-owned provider for encrypted-store integrity signals."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.time_utils import utc_now

_EXTERNAL_FAILURES = frozenset({"keychain_unreachable_at_startup"})
"""Failure modes owned by the host rather than by stored bytes.

They count as external blocks, not integrity failures: the store is intact
and the credential backend is not answering.
"""
_KNOWN_STATUSES = frozenset({"ACTIVATION", "FAIL", "INFO", "OK", "SKIP", "WARN"})


class StorageEncryptionProvider:
    """Bounded key/meta-store availability without walking project stores."""

    provider_id = "storage.encryption.provider"
    provider_version = "2"

    def __init__(
        self,
        home: Path,
        *,
        master_supplier: Callable[[], Any] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._master_supplier = master_supplier or self._resolve_master
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("storage encryption provider received the wrong health contract")
        meta_path = self._home / "meta.enc"
        try:
            stat = meta_path.stat()
        except FileNotFoundError:
            return self._result(
                ObservationVerdict.NOT_APPLICABLE,
                "storage_not_initialized",
                {"encrypted_meta_stores": 0, "strong_key_tiers": 0},
            )
        except OSError:
            return self._result(
                ObservationVerdict.FAIL,
                "storage_authority_unreadable",
                {"encrypted_meta_stores": 1, "strong_key_tiers": 0},
            )
        if not file_probe.path_is_file(meta_path) or stat.st_size <= 0:
            return self._result(
                ObservationVerdict.FAIL,
                "storage_authority_invalid",
                {"encrypted_meta_stores": 1, "strong_key_tiers": 0},
            )
        from daecore.storage.database import EncryptedDbUnavailable, require_storage_driver

        try:
            require_storage_driver()
        except EncryptedDbUnavailable:
            # The runtime is damaged, not the key: no key could open the store.
            return self._result(
                ObservationVerdict.FAIL,
                "storage_driver_missing",
                {"encrypted_meta_stores": 1, "strong_key_tiers": 0},
            )
        try:
            master = self._master_supplier()
        except Exception:  # noqa: BLE001 - unavailable key is health evidence
            return self._result(
                ObservationVerdict.FAIL,
                "store_locked",
                {"encrypted_meta_stores": 1, "strong_key_tiers": 0},
            )
        key = getattr(master, "key", None)
        if not isinstance(key, bytes | bytearray) or len(key) != 32:
            return self._result(
                ObservationVerdict.FAIL,
                "store_locked",
                {"encrypted_meta_stores": 1, "strong_key_tiers": 0},
            )
        strong = bool(getattr(master, "strong", False))
        verdict = ObservationVerdict.PASS if strong else ObservationVerdict.WARN
        reason = "encrypted_storage_available" if strong else "weak_key_tier"
        return self._result(
            verdict,
            reason,
            {"encrypted_meta_stores": 1, "strong_key_tiers": int(strong)},
        )

    def _resolve_master(self):
        from daecore.security.key_material import resolve_master

        return resolve_master()

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: Mapping[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
        )


class StorageIntegrityProvider:
    """Translate native storage probes into content-free assurance evidence."""

    provider_id = "storage.integrity-signals.provider"
    provider_version = "5"

    def __init__(
        self,
        home: Path | str | None = None,
        *,
        config: Any | None = None,
        findings_supplier: Callable[[], Iterable[Any]] | None = None,
        index_probe: Callable[[], tuple[str, str | None]] | None = None,
        clock=utc_now,
    ) -> None:
        if home is None:
            from daecore.paths import home as system_home

            home = system_home()
        self._home = Path(home)
        self._config = config
        self._findings_supplier = findings_supplier or (
            lambda: _collect_integrity_findings(self._home)
        )
        if index_probe is None:
            from daecore.storage.integrity import serving_index_encryption_probe

            def index_probe():
                return serving_index_encryption_probe(self._config)

        # Whether the search index Daecore serves is ciphertext: clean, exposed or unknown.
        self._index_probe = index_probe
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("storage provider received the wrong health contract")
        try:
            findings = tuple(self._findings_supplier())
            counts = self._classify(findings)
        except Exception:  # noqa: BLE001 - provider result must remain content-free
            return self._result(
                ObservationVerdict.FAIL,
                "storage_probe_crashed",
                {"probe_crashes": 1},
            )

        return self._result_for_counts(counts)

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("storage provider received the wrong health contract")
        try:
            counts = self._classify(tuple(self._findings_supplier()))
            state, _detail = self._index_probe()
            counts["index_unencrypted"] = int(state == "exposed")
            # Unknown, or anything the probe should never return, is not proven encrypted.
            counts["index_unverified"] = int(state not in {"clean", "exposed"})
        except Exception:  # noqa: BLE001 - any probe failure is a FAIL
            return self._result(
                ObservationVerdict.FAIL,
                "storage_probe_crashed",
                {"probe_crashes": 1},
            )
        if counts["index_unencrypted"]:
            return self._result(ObservationVerdict.FAIL, "serving_index_unencrypted", counts)
        if counts["breaches"] or counts["external_blocks"] or counts["weak_keys"] or counts["failures"]:
            return self._result_for_counts(counts)
        if counts["index_unverified"]:
            return self._result(ObservationVerdict.WARN, "serving_index_unverified", counts)
        return self._result_for_counts(counts)

    def _result_for_counts(self, counts: dict[str, int]) -> ProviderResult:
        if counts["breaches"]:
            return self._result(ObservationVerdict.FAIL, "storage_breach_detected", counts)
        if counts["external_blocks"]:
            return self._result(ObservationVerdict.FAIL, "storage_external_block", counts)
        if counts["weak_keys"]:
            return self._result(ObservationVerdict.FAIL, "storage_weak_key", counts)
        if counts["failures"]:
            return self._result(ObservationVerdict.FAIL, "storage_integrity_failed", counts)
        if counts["warnings"]:
            return self._result(ObservationVerdict.WARN, "storage_probe_degraded", counts)
        return self._result(ObservationVerdict.PASS, "storage_integrity_verified", counts)

    @staticmethod
    def _classify(findings: tuple[Any, ...]) -> dict[str, int]:
        counts = {
            "breaches": 0,
            "external_blocks": 0,
            "failures": 0,
            "findings": len(findings),
            "warnings": 0,
            "weak_keys": 0,
        }
        for finding in findings:
            status = _value(finding, "status")
            if not isinstance(status, str) or status.upper() not in _KNOWN_STATUSES:
                raise ValueError("storage probe returned an invalid status")
            normalized_status = status.upper()
            payload = _value(finding, "payload")
            failure_mode = _value(payload, "failure_mode")
            if failure_mode is not None and not isinstance(failure_mode, str):
                raise ValueError("storage probe returned an invalid failure mode")
            if failure_mode == "page_checksum_mismatch":
                counts["breaches"] += 1
            elif failure_mode in _EXTERNAL_FAILURES and normalized_status in {
                "ACTIVATION",
                "FAIL",
            }:
                counts["external_blocks"] += 1
            elif failure_mode == "weak_key_tier" and normalized_status in {"ACTIVATION", "FAIL"}:
                counts["weak_keys"] += 1
            elif normalized_status in {"ACTIVATION", "FAIL"}:
                counts["failures"] += 1
            elif normalized_status == "WARN":
                counts["warnings"] += 1
        return counts

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: Mapping[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
        )


@dataclass(frozen=True, slots=True)
class _IntegritySignal:
    status: str
    payload: Any | None = None


@dataclass(frozen=True, slots=True)
class _IntegrityFailure:
    failure_mode: str


def _collect_integrity_findings(home: Path) -> tuple[Any, ...]:
    from daecore.storage.integrity import inspect_page_integrity

    report = inspect_page_integrity(home)
    if not report.key_available:
        return (
            _IntegritySignal(
                "FAIL",
                _IntegrityFailure("keychain_unreachable_at_startup"),
            ),
        )
    if not report.strong_key_tier:
        # Only the development key, which admitted tests may enable, is weak;
        # its stores are never inspected, so the check fails and says why.
        return (_IntegritySignal("FAIL", _IntegrityFailure("weak_key_tier")),)
    if report.breach_count:
        return (
            _IntegritySignal("FAIL", _IntegrityFailure("page_checksum_mismatch")),
        )
    if report.damaged_count:
        return (_IntegritySignal("FAIL", _IntegrityFailure("store_structure_damaged")),)
    if report.transient_count:
        return (
            _IntegritySignal(
                "WARN",
                _IntegrityFailure("page_checksum_probe_failed_transient"),
            ),
        )
    return (_IntegritySignal("OK"),)


def _value(source: Any, field: str) -> Any:
    value = getattr(source, field, None)
    if value is not None:
        return value
    if isinstance(source, Mapping):
        return source.get(field)
    return None


__all__ = ["StorageEncryptionProvider", "StorageIntegrityProvider"]
