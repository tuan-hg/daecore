from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def test_audit_and_monitoring_reports_read_the_ledger_and_projections(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.reporting import build_audit_report, build_monitoring_report
    from daecore.storage.meta_store import open_meta_store

    store = open_meta_store(tmp_path, b"a" * 32)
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

        audit = build_audit_report(ledger)
        monitoring = build_monitoring_report(ledger)

        assert (audit["schema_version"], audit["report"]) == (1, "audit")
        assert audit["completed"] is True
        assert audit["ledger_head"]["sequence"] == 1
        assert audit["events"][0]["event"] == "observation.recorded"
        assert (monitoring["schema_version"], monitoring["report"]) == (
            1,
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
