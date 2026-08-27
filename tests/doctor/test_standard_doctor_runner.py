from __future__ import annotations

from datetime import UTC, datetime


def _snapshot(health_id: str, provider_id: str, verdict):
    from daecore.assurance.monitoring import HealthSnapshot

    now = datetime(2026, 8, 14, tzinfo=UTC)
    return HealthSnapshot(
        health_id=health_id,
        provider_id=provider_id,
        scope_ref="global",
        verdict=verdict,
        evidence_digest="a" * 64,
        reason_code="verified" if verdict.value == "pass" else "proof_failed",
        observed_at=now,
        evaluated_at=now,
        event_sequence=1,
    )


def test_standard_runner_executes_only_live_bounded_providers_then_routes_repairs() -> None:
    from daecore.assurance.builtin import build_builtin_catalog
    from daecore.assurance.contracts import StandardEvidencePolicy
    from daecore.assurance.providers import ObservationVerdict
    from daecore.doctor.standard.runner import StandardDoctorRunner

    catalog = build_builtin_catalog()
    calls: list[tuple[str, str]] = []
    expected_count = len(catalog.health_contracts)

    class Monitor:
        def run_health(self, health_id, *, admit_repairs):
            assert admit_repairs is False
            calls.append(("live", health_id))
            health = catalog.health_contracts[health_id]
            return _snapshot(health_id, health.provider_id, ObservationVerdict.PASS)

        def reconcile_freshness(self, health_id, *, admit_repairs):
            assert admit_repairs is False
            calls.append(("persisted", health_id))
            health = catalog.health_contracts[health_id]
            return _snapshot(health_id, health.provider_id, ObservationVerdict.PASS)

        def admit_automatic_repairs(self, snapshot):
            assert len(calls) >= expected_count
            calls.append(("repair", snapshot.health_id))

    class Ledger:
        @staticmethod
        def active_finding(_issue_key, _scope_ref):
            return None

        @staticmethod
        def repairs_for_occurrence(_occurrence_id, _scope_ref):
            raise AssertionError("no finding means no repair projection read")

    result = StandardDoctorRunner(catalog, Monitor(), Ledger()).run()

    evidence_calls = calls[:expected_count]
    assert {
        health_id
        for kind, health_id in evidence_calls
        if kind == "live"
    } == {
        health.health_id
        for health in catalog.health_contracts.values()
        if health.standard_evidence is StandardEvidencePolicy.LIVE_BOUNDED
    }
    assert all(kind == "repair" for kind, _health_id in calls[expected_count:])
    assert result.evidence_persisted is True
    assert result.verdict.value == "pass"
    assert len(result.areas) == 9


def test_standard_runner_rechecks_index_instead_of_reusing_a_failed_receipt() -> None:
    from daecore.assurance.builtin import build_builtin_catalog
    from daecore.assurance.providers import ObservationVerdict
    from daecore.doctor.standard.runner import StandardDoctorRunner

    catalog = build_builtin_catalog()
    index_health_id = 'index.retrieval.health'
    calls: list[tuple[str, str]] = []

    class Monitor:
        def run_health(self, health_id, *, admit_repairs):
            assert admit_repairs is False
            calls.append(('live', health_id))
            health = catalog.health_contracts[health_id]
            return _snapshot(health_id, health.provider_id, ObservationVerdict.PASS)

        def reconcile_freshness(self, health_id, *, admit_repairs):
            assert admit_repairs is False
            calls.append(('persisted', health_id))
            health = catalog.health_contracts[health_id]
            verdict = (
                ObservationVerdict.FAIL
                if health_id == index_health_id
                else ObservationVerdict.PASS
            )
            return _snapshot(health_id, health.provider_id, verdict)

        @staticmethod
        def admit_automatic_repairs(_snapshot):
            return None

    class Ledger:
        @staticmethod
        def active_finding(_issue_key, _scope_ref):
            return None

    result = StandardDoctorRunner(catalog, Monitor(), Ledger()).run()

    index_check = next(
        check
        for area in result.areas
        for check in area.checks
        if check.check_id == index_health_id
    )
    assert ('live', index_health_id) in calls
    assert index_check.verdict.value == 'pass'
    assert result.verdict.value == 'pass'


def test_standard_runner_maps_unproven_evidence_to_failed() -> None:
    from daecore.assurance.builtin import build_builtin_catalog
    from daecore.assurance.providers import ObservationVerdict
    from daecore.doctor.standard.runner import StandardDoctorRunner

    catalog = build_builtin_catalog()
    failed_health = next(iter(catalog.health_contracts.values()))

    class Monitor:
        def _snapshot(self, health_id):
            health = catalog.health_contracts[health_id]
            verdict = (
                ObservationVerdict.FAIL
                if health_id == failed_health.health_id
                else ObservationVerdict.PASS
            )
            return _snapshot(health_id, health.provider_id, verdict)

        def run_health(self, health_id, *, admit_repairs):
            return self._snapshot(health_id)

        def reconcile_freshness(self, health_id, *, admit_repairs):
            return self._snapshot(health_id)

        @staticmethod
        def admit_automatic_repairs(_snapshot):
            return None

    class Ledger:
        @staticmethod
        def active_finding(_issue_key, _scope_ref):
            return None

    result = StandardDoctorRunner(catalog, Monitor(), Ledger()).run()

    assert result.verdict.value == "failed"
    check = next(
        check
        for area in result.areas
        for check in area.checks
        if check.check_id == failed_health.health_id
    )
    assert check.verdict.value == "failed"
    assert check.reason_code == "proof_failed"
