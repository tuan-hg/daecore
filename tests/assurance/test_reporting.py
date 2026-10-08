from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def test_audit_and_monitoring_reports_read_the_ledger_and_projections(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.proof import AssuranceIntegrityOwner
    from daecore.assurance.reporting import build_audit_report, build_monitoring_report
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.storage.meta_store import open_meta_store

    master_key = b"a" * 32
    store = open_meta_store(tmp_path, master_key)
    try:
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            {
                "health_id": "runtime.configuration.health",
                "provider_id": "runtime.configuration.provider",
                "provider_version": "1",
                "verdict": "pass",
                "evidence_digest": "a" * 64,
                "reason_code": "runtime_configuration_verified",
            },
            correlation_id="corr-reporting",
        )

        owner = AssuranceIntegrityOwner(
            home=tmp_path,
            ledger=ledger,
            meta_store=store,
            master_key=master_key,
        )
        proof = owner.prove_consistency()
        audit = build_audit_report(
            ledger,
            proof,
        )
        monitoring = build_monitoring_report(ledger, proof, catalog=build_builtin_catalog())

        assert (audit["schema_version"], audit["report"]) == (2, "audit")
        assert audit["completed"] is True
        assert audit["ledger_head"]["sequence"] == 1
        assert audit["events"][0]["event"] == "observation.recorded"
        assert (monitoring["schema_version"], monitoring["report"]) == (
            2,
            "monitoring",
        )
        assert monitoring["completed"] is True
        assert monitoring["providers"] == [
            {
                "health_id": "runtime.configuration.health",
                "name": "Runtime configuration",
                "area": "Runtime & configuration",
                "scope": "global",
                "verdict": "pass",
                "reason_code": "runtime_configuration_verified",
                "observed_at": monitoring["providers"][0]["observed_at"],
                "evaluated_at": monitoring["providers"][0]["evaluated_at"],
            }
        ]
        serialized = json.dumps({"audit": audit, "monitoring": monitoring}).lower()
        assert '"archon' not in serialized
        assert '"reconciler' not in serialized
    finally:
        store.close()


def test_reports_parser_exposes_neutral_readers_and_rejects_ambiguous_range() -> None:
    from daecore.cli.parser.builder import build_parser

    parser = build_parser()
    audit = parser.parse_args(["reports", "audit", "--format", "jsonl"])
    monitoring = parser.parse_args(["reports", "monitoring", "--json"])

    assert audit.reports_cmd == "audit"
    assert monitoring.reports_cmd == "monitoring"
    with pytest.raises(SystemExit) as raised:
        parser.parse_args(["reports", "audit", "--complete", "--limit", "10"])
    assert raised.value.code == 2


def test_reports_refuse_rows_beyond_the_consistency_proof(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.proof import AssuranceIntegrityOwner
    from daecore.assurance.ledger import LedgerIntegrityError
    from daecore.assurance.reporting import build_audit_report, build_monitoring_report
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.storage.meta_store import open_meta_store

    master_key = b"b" * 32
    store = open_meta_store(tmp_path, master_key)
    try:
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.DECISION_COMMITTED,
            {"decision_kind": "report-boundary", "outcome": "accepted"},
            correlation_id="report-boundary-1",
        )
        proof = AssuranceIntegrityOwner(
            home=tmp_path,
            ledger=ledger,
            meta_store=store,
            master_key=master_key,
        ).prove_consistency()
        ledger.append(
            AssuranceEventType.DECISION_COMMITTED,
            {"decision_kind": "report-boundary", "outcome": "advanced"},
            correlation_id="report-boundary-2",
        )

        with pytest.raises(LedgerIntegrityError, match="report boundary"):
            build_audit_report(ledger, proof)
        with pytest.raises(LedgerIntegrityError, match="report boundary"):
            build_monitoring_report(ledger, proof, catalog=build_builtin_catalog())
    finally:
        store.close()
