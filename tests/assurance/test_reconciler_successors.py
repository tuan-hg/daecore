from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace


def _health(module, health_id: str):
    return next(
        health
        for health in module.assurance_declarations().health_contracts
        if health.health_id == health_id
    )


def _finding(status: str, failure_mode: str | None = None):
    payload = None if failure_mode is None else SimpleNamespace(failure_mode=failure_mode)
    return SimpleNamespace(status=status, payload=payload)


def test_storage_integrity_provider_preserves_breach_and_external_classification() -> None:
    from daecore.storage import assurance
    from daecore.storage.assurance_provider import StorageIntegrityProvider

    health = _health(assurance, "storage.integrity-signals.health")
    breach = StorageIntegrityProvider(
        findings_supplier=lambda: (_finding("FAIL", "page_checksum_mismatch"),),
    ).observe(health)
    external = StorageIntegrityProvider(
        findings_supplier=lambda: (
            _finding("FAIL", "keychain_unreachable_at_startup"),
        ),
    ).observe(health)

    assert (breach.verdict.value, breach.reason_code) == (
        "fail",
        "storage_breach_detected",
    )
    assert (external.verdict.value, external.reason_code) == (
        "fail",
        "storage_external_block",
    )


def test_storage_integrity_names_the_development_key_apart_from_an_unreadable_key(
    tmp_path, monkeypatch,
) -> None:
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason
    from daecore.storage import assurance, integrity
    from daecore.storage.assurance_provider import StorageIntegrityProvider

    health = _health(assurance, "storage.integrity-signals.health")

    def observe(*, key_available: bool, strong_key_tier: bool):
        report = integrity.PageIntegrityReport(1, 0, 0, 0, key_available, strong_key_tier)
        monkeypatch.setattr(integrity, "inspect_page_integrity", lambda _home: report)
        return StorageIntegrityProvider(tmp_path).observe(health)

    weak = observe(key_available=True, strong_key_tier=False)
    unreadable = observe(key_available=False, strong_key_tier=False)
    # A full Doctor run also checks the served index; one not proven encrypted must not hide the weak key.
    campaign = StorageIntegrityProvider(
        findings_supplier=lambda: (_finding("FAIL", "weak_key_tier"),),
        index_probe=lambda: ("unknown", None),
    ).observe_campaign(health, None)

    assert (weak.verdict.value, weak.reason_code) == ("fail", "storage_weak_key")
    assert (campaign.verdict.value, campaign.reason_code) == ("fail", "storage_weak_key")
    assert (unreadable.verdict.value, unreadable.reason_code) == ("fail", "storage_external_block")
    # An unreadable key is the operating system's credential store not answering, not another task.
    assert "credential store" in message_for_reason("storage_external_block")
    # Doctor's own read can fail while the service holds the key, so the fix never restarts the service.
    assert "`daecore restart`" not in action_for_reason("storage_external_block")
    for reason in ("storage_weak_key", "weak_key_tier"):
        assert "development key" in message_for_reason(reason)
        assert "credential store" in action_for_reason(reason)


def test_a_store_with_broken_structure_fails_the_check_without_a_breach(tmp_path, monkeypatch) -> None:
    from daecore.storage import assurance, integrity
    from daecore.storage.assurance_provider import StorageIntegrityProvider

    report = integrity.PageIntegrityReport(1, 0, 0, 0, True, True, damaged_count=1)
    monkeypatch.setattr(integrity, "inspect_page_integrity", lambda _home: report)
    result = StorageIntegrityProvider(tmp_path).observe(_health(assurance, "storage.integrity-signals.health"))

    assert (result.verdict.value, result.reason_code) == ("fail", "storage_integrity_failed")


def test_storage_integrity_provider_keeps_warning_distinct_from_failure() -> None:
    from daecore.storage import assurance
    from daecore.storage.assurance_provider import StorageIntegrityProvider

    health = _health(assurance, "storage.integrity-signals.health")
    warning = StorageIntegrityProvider(
        findings_supplier=lambda: (_finding("WARN", "probe_degraded"),),
    ).observe(health)
    clean = StorageIntegrityProvider(
        findings_supplier=lambda: (_finding("OK"), _finding("SKIP")),
    ).observe(health)

    assert warning.verdict.value == "warn"
    assert warning.reason_code == "storage_probe_degraded"
    assert clean.verdict.value == "pass"
    assert clean.reason_code == "storage_integrity_verified"


def test_storage_integrity_provider_sanitizes_probe_crashes() -> None:
    from daecore.storage import assurance
    from daecore.storage.assurance_provider import StorageIntegrityProvider

    def crash():
        raise RuntimeError(r"private C:\operator\key")

    health = _health(assurance, "storage.integrity-signals.health")
    result = StorageIntegrityProvider(findings_supplier=crash).observe(health)

    assert result.verdict.value == "fail"
    assert result.reason_code == "storage_probe_crashed"
    assert "operator" not in repr(result)


def test_storage_integrity_observation_never_publishes_breach_state() -> None:
    from daecore.storage import assurance
    from daecore.storage.assurance_provider import StorageIntegrityProvider

    health = _health(assurance, "storage.integrity-signals.health")
    provider = StorageIntegrityProvider(
        findings_supplier=lambda: (_finding("FAIL", "page_checksum_mismatch"),),
    )

    result = provider.observe(health)

    assert result.reason_code == "storage_breach_detected"
    assert not hasattr(provider, "reconcile_observation")


def test_storage_fails_an_unencrypted_served_index_and_warns_when_it_is_unknown() -> None:
    from daecore.storage import assurance
    from daecore.storage.assurance_provider import StorageIntegrityProvider

    health = _health(assurance, "storage.integrity-signals.health")

    def observe(findings, state):
        return StorageIntegrityProvider(
            findings_supplier=lambda: findings, index_probe=lambda: (state, None),
        ).observe_campaign(health, None)

    exposed = observe((_finding("OK"),), "exposed")
    unknown = observe((_finding("OK"),), "unknown")
    invalid = observe((_finding("OK"),), "garbled")
    breached_with_unknown_index = observe((_finding("FAIL", "page_checksum_mismatch"),), "unknown")

    assert (exposed.verdict.value, exposed.reason_code) == ("fail", "serving_index_unencrypted")
    # Anything but a proven clean index is not proven encrypted.
    for result in (unknown, invalid):
        assert (result.verdict.value, result.reason_code) == ("warn", "serving_index_unverified")
    assert (breached_with_unknown_index.verdict.value, breached_with_unknown_index.reason_code) == (
        "fail", "storage_breach_detected")


def test_monitoring_integrity_observation_never_publishes_breach_state() -> None:
    from daecore.assurance.control import assurance_declarations
    from daecore.assurance.control_provider import MonitoringRepairProvider
    from daecore.assurance.integrity.proof import (
        IntegrityProof,
        IntegrityProofLevel,
        IntegrityProofVerdict,
    )

    calls: list[str] = []

    class Owner:
        def prove_bounded(self):
            calls.append("prove")
            return IntegrityProof(
                IntegrityProofLevel.BOUNDED,
                IntegrityProofVerdict.FAIL,
                "assurance_integrity_failed",
            )

    health = next(iter(assurance_declarations().health_contracts))
    provider = MonitoringRepairProvider(Owner())

    result = provider.observe(health)

    assert result.reason_code == "assurance_integrity_failed"
    assert calls == ["prove"]
    assert not hasattr(provider, "reconcile_observation")


def _event_issue(code: str, event_name: str, timestamp: str):
    return SimpleNamespace(
        code=code,
        event_name=event_name,
        event_timestamp=timestamp,
    )


def _event_health():
    from daecore.observability import assurance

    return _health(assurance, "observability.event-schema.health")


def test_event_schema_provider_preserves_drift_and_persistent_patch_boundary(tmp_path) -> None:
    from daecore.observability.assurance_provider import EventSchemaProvider

    now = datetime(2026, 8, 14, 12, tzinfo=UTC)
    one_issue = SimpleNamespace(
        issues=[_event_issue("unknown_event_name", "private-event", now.isoformat())],
        files_checked=1,
        records_checked=1,
        verified_at=now.isoformat(),
    )
    persistent = SimpleNamespace(
        issues=[
            _event_issue("unknown_event_name", "private-event", now.isoformat())
            for _ in range(3)
        ],
        files_checked=1,
        records_checked=3,
        verified_at=now.isoformat(),
    )

    drift = EventSchemaProvider(tmp_path, report_supplier=lambda: one_issue).observe(
        _event_health()
    )
    blocked = EventSchemaProvider(tmp_path, report_supplier=lambda: persistent).observe(
        _event_health()
    )

    assert (drift.verdict.value, drift.reason_code) == ("warn", "event_schema_drift")
    assert (blocked.verdict.value, blocked.reason_code) == (
        "fail",
        "event_schema_patch_required",
    )
    assert "private-event" not in repr(drift)
    assert "private-event" not in repr(blocked)


def test_event_schema_provider_passes_clean_report_and_sanitizes_crash(tmp_path) -> None:
    from daecore.observability.assurance_provider import EventSchemaProvider

    clean_report = SimpleNamespace(
        issues=[],
        files_checked=2,
        records_checked=7,
        verified_at="2026-08-14T12:00:00Z",
    )
    clean = EventSchemaProvider(tmp_path, report_supplier=lambda: clean_report).observe(
        _event_health()
    )
    grown_report = SimpleNamespace(**{**vars(clean_report), "files_checked": 3, "records_checked": 70})
    grown = EventSchemaProvider(tmp_path, report_supplier=lambda: grown_report).observe(
        _event_health()
    )

    def crash():
        raise OSError(r"private C:\operator\events")

    failed = EventSchemaProvider(tmp_path, report_supplier=crash).observe(_event_health())

    assert (clean.verdict.value, clean.reason_code) == (
        "pass",
        "event_schema_verified",
    )
    # Scanning more of the growing logs is not changed health: the totals
    # are measures, outside the stored facts and their evidence digest.
    assert dict(clean.measures) == {"files_checked": 2, "records_checked": 7}
    assert dict(grown.measures) == {"files_checked": 3, "records_checked": 70}
    assert (grown.counts, grown.evidence_digest) == (clean.counts, clean.evidence_digest)
    assert (failed.verdict.value, failed.reason_code) == (
        "fail",
        "event_schema_probe_crashed",
    )
    assert "operator" not in repr(failed)
