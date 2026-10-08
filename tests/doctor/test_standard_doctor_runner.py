from __future__ import annotations

from datetime import UTC, datetime


def _snapshot(health_id: str, provider_id: str, verdict, *, reason_code=None):
    from daecore.assurance.monitoring import HealthSnapshot

    now = datetime(2026, 8, 14, tzinfo=UTC)
    return HealthSnapshot(
        health_id=health_id,
        provider_id=provider_id,
        scope_ref="global",
        verdict=verdict,
        evidence_digest="a" * 64,
        reason_code=reason_code,
        observed_at=now,
        evaluated_at=now,
        event_sequence=1,
    )


class _Ledger:
    @staticmethod
    def standard_projection_snapshot():
        from contextlib import nullcontext

        return nullcontext()

    @staticmethod
    def active_finding(_issue_key, _scope_ref):
        return None

    @staticmethod
    def repairs_for_occurrence(_occurrence_id, _scope_ref):
        raise AssertionError("no finding means no repair projection read")

    @staticmethod
    def verify_standard_projection_links(*, snapshots, findings):
        assert len(snapshots) == 13
        assert findings == ()


class _UnchangedEvidence:
    @staticmethod
    def apply_freshness(snapshot):
        return snapshot

    @staticmethod
    def current_evidence(snapshot):
        return snapshot


def test_standard_runner_reads_each_persisted_snapshot_once_and_never_repairs() -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.doctor.standard.runner import StandardDoctorRunner

    catalog = build_builtin_catalog()
    calls: list[str] = []

    class Monitor(_UnchangedEvidence):
        def recorded_snapshot(self, health_id):
            calls.append(health_id)
            health = catalog.health_contracts[health_id]
            return _snapshot(
                health_id,
                health.provider_id,
                ObservationVerdict.PASS,
                reason_code="verified",
            )

    result = StandardDoctorRunner(catalog, Monitor(), _Ledger()).run()

    assert calls == [health.health_id for health in catalog.ordered_health_contracts]
    assert result.evidence_persisted is False
    assert result.verdict.value == "pass"
    assert len(result.areas) == 9


def test_standard_runner_reports_unproven_persisted_evidence_as_failed() -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.doctor.standard.runner import StandardDoctorRunner

    catalog = build_builtin_catalog()
    failed_health = catalog.ordered_health_contracts[0]

    class Monitor(_UnchangedEvidence):
        def recorded_snapshot(self, health_id):
            health = catalog.health_contracts[health_id]
            failed = health_id == failed_health.health_id
            return _snapshot(
                health_id,
                health.provider_id,
                ObservationVerdict.FAIL if failed else ObservationVerdict.PASS,
                reason_code="evidence_missing" if failed else "verified",
            )

    result = StandardDoctorRunner(catalog, Monitor(), _Ledger()).run()

    assert result.verdict.value == "failed"
    check = next(
        check
        for area in result.areas
        for check in area.checks
        if check.check_id == failed_health.health_id
    )
    assert check.reason_code == "evidence_missing"
    assert check.action == "Run `daecore doctor --deep` for current evidence."
