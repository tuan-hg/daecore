"""A replacement index cannot inherit the previous generation's health verdict."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.assurance.builtin import build_builtin_catalog
from daecore.assurance.monitoring import AssuranceMonitor
from daecore.assurance.providers import ProviderRegistry
from daecore.doctor.standard.runner import StandardDoctorRunner
from daecore.retrieval.assurance_provider import RetrievalInspection, RetrievalProvider
from daecore.storage.index.generations import generation_path, pointer_path, read_pointer
from daecore.storage.meta_store import open_meta_store


@pytest.fixture
def evidence(tmp_path, canonical_store_authority):
    now = [datetime(2026, 9, 29, 12, tzinfo=UTC)]
    base = tmp_path / "index.db"
    failed = [False]
    calls = []

    def publish(generation):
        target = generation_path(base, generation)
        target.write_bytes(b"generation metadata fixture; no provider may open it")
        pointer_path(base).write_text(json.dumps({
            "schema": 1, "generation": generation, "filename": target.name,
            "created_at": now[0].timestamp(),
        }), encoding="utf-8")

    def inspect():
        pointer = read_pointer(base)
        generation = pointer.generation if pointer else None
        calls.append(generation)
        return RetrievalInspection(present=pointer is not None, generation=generation,
                                   config_hash_faults=int(failed[0]))

    publish(1)
    store = open_meta_store(tmp_path, b"m" * 32)
    try:
        catalog = build_builtin_catalog()
        provider = RetrievalProvider(SimpleNamespace(index_path=base), b"m" * 32,
                                     workspace_count=1, inspector=inspect,
                                     clock=lambda: now[0])
        ledger = store.assurance_ledger()
        monitor = AssuranceMonitor(catalog, ProviderRegistry((provider,)), ledger,
                                   clock=lambda: now[0])
        runner = StandardDoctorRunner(catalog, monitor, ledger)

        def check():
            return next(check for area in runner.run().areas for check in area.checks
                        if check.check_id == "index.retrieval.health")

        yield SimpleNamespace(now=now, base=base, failed=failed, calls=calls,
                              publish=publish, ledger=ledger, monitor=monitor, check=check,
                              store_path=store.store_path, runner=runner, provider=provider)
    finally:
        store.close()


@pytest.mark.parametrize("previous_failed", [False, True])
@pytest.mark.parametrize("replacement_failed", [False, True])
def test_replacement_waits_for_its_own_observation(evidence, previous_failed, replacement_failed):
    evidence.failed[0] = previous_failed
    evidence.monitor.run_health("index.retrieval.health")
    assert evidence.check().verdict.value == ("failed" if previous_failed else "pass")
    before = evidence.ledger.head()

    evidence.now[0] += timedelta(seconds=1)
    evidence.publish(2)
    pending = evidence.check()
    assert pending.verdict.value == "attention"
    assert pending.reason_code == "evidence_changed"
    assert pending.counts == {}
    assert pending.findings == ()
    assert "refresh --all" not in (pending.action or "")
    assert evidence.calls == [1]  # Doctor reads identity, never runs the inspector.
    assert evidence.ledger.head() == before

    # Replacement evidence takes priority over ordinary due checks, including
    # the startup queue. A fresh failure remains a real failure.
    assert evidence.monitor.due_health_ids()[0] == "index.retrieval.health"
    evidence.failed[0] = replacement_failed
    evidence.monitor.run_due(max_checks=1)
    checked = evidence.check()
    assert checked.verdict.value == ("failed" if replacement_failed else "pass")
    assert checked.counts["generation"] == 2
    assert checked.counts["config_hash_faults"] == int(replacement_failed)
    assert evidence.calls == [1, 2]
    assert evidence.monitor.due_health_ids()[0] != "index.retrieval.health"


def test_recheck_that_never_finishes_becomes_overdue(evidence):
    evidence.monitor.run_health("index.retrieval.health")
    evidence.now[0] += timedelta(seconds=1)
    evidence.publish(2)
    evidence.now[0] += timedelta(seconds=481)
    checked = evidence.check()
    assert checked.verdict.value == "failed"
    assert checked.reason_code == "evidence_recheck_overdue"
    assert checked.counts == {}
    assert evidence.calls == [1]


@pytest.mark.parametrize("damage", ["schema", "missing_pointer", "missing_target", "future", "nan"])
def test_unreadable_replacement_cannot_keep_an_old_pass(evidence, damage):
    evidence.monitor.run_health("index.retrieval.health")
    evidence.publish(2)
    path = pointer_path(evidence.base)
    if damage == "schema":
        path.write_text('{"schema":999}', encoding="utf-8")
    elif damage == "missing_pointer":
        path.unlink()
    elif damage == "missing_target":
        generation_path(evidence.base, 2).unlink()
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["created_at"] = (
            (evidence.now[0] + timedelta(seconds=60)).timestamp()
            if damage == "future" else float("nan")
        )
        path.write_text(json.dumps(payload), encoding="utf-8")
    checked = evidence.check()
    assert checked.verdict.value == "failed"
    assert checked.reason_code == "evidence_subject_unavailable"
    assert evidence.calls == [1]


def test_first_generation_replaces_missing_index_evidence(evidence):
    pointer_path(evidence.base).unlink()
    evidence.monitor.run_health("index.retrieval.health")
    assert evidence.check().reason_code == "retrieval_generation_missing"
    evidence.now[0] += timedelta(seconds=1)
    evidence.publish(1)
    assert evidence.check().reason_code == "evidence_changed"
    evidence.monitor.run_due(max_checks=1)
    assert evidence.check().verdict.value == "pass"
    assert evidence.calls == [None, 1]


def test_rollback_also_requires_observation_and_keeps_old_findings_until_then(evidence):
    evidence.publish(2)
    evidence.failed[0] = True
    evidence.monitor.run_health("index.retrieval.health")
    findings = evidence.ledger.findings()
    assert len(findings) == 1
    evidence.now[0] += timedelta(seconds=1)
    evidence.publish(1)
    assert evidence.check().reason_code == "evidence_changed"
    assert evidence.ledger.findings() == findings
    evidence.failed[0] = False
    evidence.monitor.run_due(max_checks=1)
    assert evidence.check().verdict.value == "pass"
    assert evidence.ledger.active_finding("index.retrieval:global", "global") is None
    assert evidence.calls == [2, 1]


def test_replacement_never_hides_an_active_breach(evidence):
    from daecore.assurance.events import AssuranceEventType

    evidence.monitor.run_health("index.retrieval.health")
    evidence.ledger.append(
        AssuranceEventType.BREACH_OPENED,
        {"issue_key": "ledger:global", "state": "open"},
        correlation_id="generation-breach",
    )
    evidence.publish(2)
    checked = evidence.check()
    assert checked.verdict.value == "failed"
    assert checked.reason_code == "breach_active"


@pytest.mark.parametrize("previous_failed", [False, True])
@pytest.mark.parametrize("age", [0, 301, 481])
def test_replacement_cannot_hide_tampered_recorded_evidence(evidence, previous_failed, age):
    from contextlib import closing

    from daecore.assurance.ledger import LedgerIntegrityError
    from daecore.security.key_material import derive_meta_key
    from daecore.storage.database.encrypted import open_encrypted_db

    evidence.failed[0] = previous_failed
    evidence.monitor.run_health("index.retrieval.health")
    evidence.now[0] += timedelta(seconds=age)
    evidence.publish(2)
    with closing(open_encrypted_db(evidence.store_path, derive_meta_key(b"m" * 32))) as connection:
        connection.execute(
            "UPDATE assurance_monitor_state SET evidence_digest=? "
            "WHERE health_id='index.retrieval.health'", ("a" * 64,),
        )
        connection.commit()
    with pytest.raises(LedgerIntegrityError, match="not linked"):
        evidence.check()


def test_continuous_replacements_do_not_starve_other_due_checks(evidence):
    evidence.monitor.run_health("index.retrieval.health")
    chosen = []
    for generation in range(2, 14):
        evidence.now[0] += timedelta(seconds=5)
        evidence.publish(generation)
        chosen.append(evidence.monitor.run_due(max_checks=1)[0].health_id)
    assert chosen[0] == "index.retrieval.health"
    assert chosen[::2] == ["index.retrieval.health"] * 6
    assert all(health_id != "index.retrieval.health" for health_id in chosen[1::2])


def test_startup_batch_does_not_leave_recheck_priority_throttled(evidence):
    evidence.monitor.run_health("index.retrieval.health")
    evidence.publish(2)
    initial = evidence.monitor.run_due()
    assert initial[0].health_id == "index.retrieval.health"
    assert len(initial) == 13
    evidence.now[0] += timedelta(seconds=121)
    evidence.publish(3)
    assert evidence.monitor.due_health_ids()[0] == "index.retrieval.health"


def test_pending_output_does_not_repeat_old_fault_or_rebuild_advice(evidence):
    import io

    from daecore.doctor.standard.render import render_human

    evidence.failed[0] = True
    evidence.monitor.run_health("index.retrieval.health")
    evidence.publish(2)
    stream = io.StringIO()
    render_human(evidence.runner.run(), stream=stream)
    output = stream.getvalue()
    assert "The index changed; verification is pending." in output
    assert "configuration mismatch" not in output
    assert "refresh --all" not in output
    assert "Wait for the background check" in output


@pytest.mark.parametrize("previous_failed", [False, True])
def test_concurrent_observation_is_not_mistaken_for_tampered_evidence(evidence, previous_failed):
    evidence.failed[0] = previous_failed
    evidence.monitor.run_health("index.retrieval.health")
    writer_store = open_meta_store(evidence.store_path.parent, b"m" * 32)
    try:
        writer = AssuranceMonitor(
            build_builtin_catalog(), ProviderRegistry((evidence.provider,)),
            writer_store.assurance_ledger(), clock=lambda: evidence.now[0],
        )

        class RacingMonitor:
            def recorded_snapshot(self, health_id):
                snapshot = evidence.monitor.recorded_snapshot(health_id)
                if health_id == "index.retrieval.health":
                    # A separate real connection commits while Doctor has
                    # collected a row but has not yet verified its source.
                    evidence.now[0] += timedelta(seconds=1)
                    evidence.failed[0] = not previous_failed
                    writer.run_health(health_id)
                return snapshot

            def __getattr__(self, name):
                return getattr(evidence.monitor, name)

        result = StandardDoctorRunner(build_builtin_catalog(), RacingMonitor(), evidence.ledger).run()
        checked = next(check for area in result.areas for check in area.checks
                       if check.check_id == "index.retrieval.health")
        assert checked.verdict.value == ("failed" if previous_failed else "pass")
        # The snapshot ends with the report. A new report sees the committed
        # replacement, including a newly recorded failure.
        assert evidence.check().verdict.value == ("pass" if previous_failed else "failed")
    finally:
        writer_store.close()
