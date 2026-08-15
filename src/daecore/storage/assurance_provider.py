"""Feature-owned provider for encrypted-store integrity signals."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.time_utils import utc_now

_EXTERNAL_FAILURES = frozenset({
    "keychain_unreachable_at_startup",
    "machine_derived_tier_refused",
    "tpm_unavailable_after_opt_in",
})
_KNOWN_STATUSES = frozenset({"ACTIVATION", "FAIL", "INFO", "OK", "SKIP", "WARN"})


class StorageEncryptionProvider:
    """Bounded key/meta-store availability without walking project stores."""

    provider_id = "storage.encryption.provider"
    provider_version = "1"

    def __init__(
        self,
        home: Path,
        *,
        key_verdict_supplier: Callable[[], Any] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._key_verdict_supplier = key_verdict_supplier or self._resolve_key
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
        if not meta_path.is_file() or stat.st_size <= 0:
            return self._result(
                ObservationVerdict.FAIL,
                "storage_authority_invalid",
                {"encrypted_meta_stores": 1, "strong_key_tiers": 0},
            )
        try:
            key_verdict = self._key_verdict_supplier()
        except Exception:  # noqa: BLE001 - unavailable key is health evidence
            return self._result(
                ObservationVerdict.FAIL,
                "store_locked",
                {"encrypted_meta_stores": 1, "strong_key_tiers": 0},
            )
        key = getattr(key_verdict, "key", None)
        backend = getattr(getattr(key_verdict, "backend", None), "value", None)
        if not isinstance(key, bytes | bytearray) or len(key) != 32:
            return self._result(
                ObservationVerdict.FAIL,
                "store_locked",
                {"encrypted_meta_stores": 1, "strong_key_tiers": 0},
            )
        strong = backend in {"tpm", "os_keychain"}
        verdict = ObservationVerdict.PASS if strong else ObservationVerdict.WARN
        reason = "encrypted_storage_available" if strong else "weak_key_tier"
        return self._result(
            verdict,
            reason,
            {"encrypted_meta_stores": 1, "strong_key_tiers": int(strong)},
        )

    def _resolve_key(self):
        from daecore.security.sqlcipher_keystore import resolve_key

        return resolve_key(
            config=None,
            encryption_required=False,
            create=False,
            existing_store=True,
        )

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
    provider_version = "1"

    def __init__(
        self,
        home: Path | str | None = None,
        *,
        config: Any | None = None,
        findings_supplier: Callable[[], Iterable[Any]] | None = None,
        plaintext_inspector: Callable[[], Any] | None = None,
        breach_watcher: Any | None = None,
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
        if plaintext_inspector is None:
            from daecore.storage.integrity import inspect_plaintext_residue

            def default_plaintext_inspector():
                return inspect_plaintext_residue(self._home, self._config)

            plaintext_inspector = default_plaintext_inspector
        self._plaintext_inspector = plaintext_inspector
        self._breach_watcher = breach_watcher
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

    def observe_deep(self, health: HealthContract, _plan: Any) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("storage provider received the wrong health contract")
        try:
            counts = self._classify(tuple(self._findings_supplier()))
            plaintext = self._plaintext_inspector()
            counts["plaintext_exposures"] = int(plaintext.exposure_count)
            counts["plaintext_unverified"] = int(plaintext.unverified_count)
        except Exception:  # content-free failure, including census path races
            return self._result(
                ObservationVerdict.FAIL,
                "storage_probe_crashed",
                {"probe_crashes": 1},
            )
        if counts["plaintext_exposures"]:
            return self._result(
                ObservationVerdict.FAIL,
                "plaintext_residue_detected",
                counts,
            )
        if counts["breaches"] or counts["external_blocks"] or counts["failures"]:
            return self._result_for_counts(counts)
        if counts["plaintext_unverified"]:
            return self._result(
                ObservationVerdict.WARN,
                "plaintext_residue_unverified",
                counts,
            )
        return self._result_for_counts(counts)

    def _result_for_counts(self, counts: dict[str, int]) -> ProviderResult:
        if counts["breaches"]:
            return self._result(ObservationVerdict.FAIL, "storage_breach_detected", counts)
        if counts["external_blocks"]:
            return self._result(ObservationVerdict.FAIL, "storage_external_block", counts)
        if counts["failures"]:
            return self._result(ObservationVerdict.FAIL, "storage_integrity_failed", counts)
        if counts["warnings"]:
            return self._result(ObservationVerdict.WARN, "storage_probe_degraded", counts)
        return self._result(ObservationVerdict.PASS, "storage_integrity_verified", counts)

    def reconcile_observation(self, result: ProviderResult) -> None:
        """Persist the fail-closed sentinel only after evidence is durable."""
        if (
            self._breach_watcher is not None
            and result.reason_code == "storage_breach_detected"
        ):
            self._breach_watcher.record_page_integrity_failure(
                "storage_breach_detected"
            )

    @staticmethod
    def _classify(findings: tuple[Any, ...]) -> dict[str, int]:
        counts = {
            "breaches": 0,
            "external_blocks": 0,
            "failures": 0,
            "findings": len(findings),
            "warnings": 0,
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
    if not report.key_available or not report.strong_key_tier:
        return (
            _IntegritySignal(
                "FAIL",
                _IntegrityFailure("keychain_unreachable_at_startup"),
            ),
        )
    if report.breach_count:
        return (
            _IntegritySignal("FAIL", _IntegrityFailure("page_checksum_mismatch")),
        )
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
