from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def _open(tmp_path):
    from daecore.storage.meta_store import open_meta_store

    return open_meta_store(tmp_path, b"a" * 32)


def _observation_payload(*, verdict: str = "pass") -> dict[str, object]:
    return {
        "health_id": "runtime.configuration.health",
        "provider_id": "runtime.configuration.provider",
        "provider_version": "1",
        "verdict": verdict,
        "evidence_digest": "a" * 64,
        "counts": {"checks": 1},
    }


@pytest.mark.parametrize('method', ['verify_integrity', 'verify_hot_integrity'])
def test_integrity_reads_do_not_mix_concurrent_commits(tmp_path, method):
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.ledger import AssuranceLedger
    from daecore.security.key_material import derive_meta_key
    from daecore.storage.database import open_encrypted_db

    store = _open(tmp_path)
    writer = store.assurance_ledger()
    writer.append(AssuranceEventType.OBSERVATION_RECORDED, _observation_payload(), correlation_id='before-read')
    reader = open_encrypted_db(tmp_path / 'meta.enc', derive_meta_key(b'a' * 32), mode='recovery-ro')
    fired = []

    def trace(sql):
        prefix = ('SELECT sequence, event_hash FROM assurance_ledger' if method == 'verify_hot_integrity'
                  else 'SELECT * FROM assurance_ledger ORDER BY sequence')
        if not fired and sql.startswith(prefix):
            fired.append(True)
            writer.append(AssuranceEventType.OBSERVATION_RECORDED, _observation_payload(), correlation_id='during-read')

    try:
        ledger = AssuranceLedger(lambda: reader)
        reader.set_trace_callback(trace)
        getattr(ledger, method)()
        assert fired
        assert not reader.in_transaction
        reader.set_trace_callback(None)
        from daecore.sqlite_identity import read_snapshot

        with read_snapshot(reader):
            assert ledger.verify_integrity().sequence == 2
            assert ledger.verify_projection_consistency_boundary()[0].sequence == 2
            assert reader.in_transaction
    finally:
        reader.close()
        store.close()


def test_every_event_type_has_exactly_one_family() -> None:
    from daecore.assurance.events import AssuranceEventType, event_family

    assert {event_family(event_type) for event_type in AssuranceEventType}
    assert len(tuple(AssuranceEventType)) == len({event_type.value for event_type in AssuranceEventType})


def test_append_is_hash_chained_and_projects_in_the_same_transaction(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        observation = ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            _observation_payload(),
            correlation_id="corr-observe-1",
        )
        finding = ledger.append(
            AssuranceEventType.FINDING_OPENED,
            {
                "issue_key": "runtime.configuration:global",
                "occurrence_id": "occ-1",
                "health_id": "runtime.configuration.health",
                "state": "open",
                "evidence_digest": "b" * 64,
            },
            correlation_id="corr-observe-1",
        )

        assert observation.sequence == 1
        assert finding.sequence == 2
        assert finding.prev_hash == observation.event_hash
        ledger.verify_integrity()
        assert ledger.monitor_states()[0]["verdict"] == "pass"
        assert ledger.findings()[0]["occurrence_id"] == "occ-1"
        assert ledger.findings()[0]["state"] == "open"
    finally:
        store.close()


def test_duplicate_event_id_is_idempotent_but_conflicting_reuse_fails(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.ledger import DuplicateEventConflictError

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        first = ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            _observation_payload(),
            event_id="AE-retry-1",
            correlation_id="corr-1",
        )
        replay = ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            _observation_payload(),
            event_id="AE-retry-1",
            correlation_id="corr-1",
        )
        assert replay == first
        assert len(ledger.events()) == 1

        with pytest.raises(DuplicateEventConflictError):
            ledger.append(
                AssuranceEventType.OBSERVATION_RECORDED,
                _observation_payload(verdict="failed"),
                event_id="AE-retry-1",
                correlation_id="corr-1",
            )
    finally:
        store.close()


def test_heartbeat_anchors_are_ledger_owned(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType

    store = _open(tmp_path)
    try:
        with pytest.raises(ValueError, match="ledger-owned"):
            store.assurance_ledger().append(
                AssuranceEventType.OBSERVATION_HEARTBEAT,
                {
                    "heartbeat_root": "a" * 64,
                    "evaluation_count": 1,
                    "window_started_at": "2026-08-14T00:00:00Z",
                    "window_ended_at": "2026-08-14T00:00:00Z",
                    "observations": [
                        {
                            "scope_ref": "global",
                            "evaluated_at": "2026-08-14T00:00:00Z",
                            "observation": _observation_payload(),
                        }
                    ],
                },
                correlation_id="forged-heartbeat",
            )
        assert store.assurance_ledger().events() == ()
    finally:
        store.close()


def test_heartbeat_requires_an_unchanged_projected_observation(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        with pytest.raises(ValueError, match="current observation"):
            ledger.record_heartbeat(
                _observation_payload(),
                timestamp="2026-08-14T00:00:00Z",
            )

        ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            _observation_payload(),
            correlation_id="initial-observation",
            timestamp="2026-08-14T00:00:00Z",
        )
        with pytest.raises(ValueError, match="unchanged observation"):
            ledger.record_heartbeat(
                _observation_payload(verdict="fail"),
                timestamp="2026-08-14T00:01:00Z",
            )

        assert ledger.heartbeat_journal_size() == 0
        assert ledger.monitor_states()[0]["verdict"] == "pass"
    finally:
        store.close()


@pytest.mark.parametrize(
    "payload",
    [
        {**_observation_payload(), "body": "private memory"},
        {**_observation_payload(), "detail": "private memory"},
        {**_observation_payload(), "detail": "C:\\Users\\operator\\private.txt"},
        {**_observation_payload(), "query": "what did the operator say"},
        {**_observation_payload(), "evidence_digest": "not-a-digest"},
    ],
)
def test_content_or_private_paths_are_rejected_before_append(tmp_path, payload) -> None:
    from daecore.assurance.events import AssuranceEventType, EvidencePrivacyError

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        with pytest.raises(EvidencePrivacyError):
            ledger.append(
                AssuranceEventType.OBSERVATION_RECORDED,
                payload,
                correlation_id="corr-private",
            )
        assert ledger.events() == ()
    finally:
        store.close()


@pytest.mark.parametrize(
    "observation",
    [
        {**_observation_payload(), "counts": {"prompt_text": 1}},
        {**_observation_payload(), "reason_code": "C:\\Users\\operator\\private.txt"},
        {**_observation_payload(), "body": "private memory"},
    ],
)
def test_heartbeat_rejects_content_inside_a_summarized_observation(observation) -> None:
    from daecore.assurance.events import (
        AssuranceEventType,
        EvidencePrivacyError,
        validate_event_payload,
    )

    heartbeat = {
        "heartbeat_root": "b" * 64,
        "evaluation_count": 1,
        "window_started_at": "2026-01-01T00:00:00Z",
        "window_ended_at": "2026-01-01T00:05:00Z",
        "observations": [
            {
                "scope_ref": "global",
                "evaluated_at": "2026-01-01T00:05:00Z",
                "observation": observation,
            }
        ],
    }
    with pytest.raises(EvidencePrivacyError):
        validate_event_payload(AssuranceEventType.OBSERVATION_HEARTBEAT, heartbeat)


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("correlation_id", "C:\\Users\\operator\\trace"),
        ("correlation_id", "contains private prose"),
        ("event_id", "../event"),
        ("event_id", "event/child"),
    ],
)
def test_event_identity_fields_accept_only_opaque_references(
    tmp_path,
    argument: str,
    value: str,
) -> None:
    from daecore.assurance.events import AssuranceEventType, EvidencePrivacyError

    store = _open(tmp_path)
    try:
        kwargs = {"correlation_id": "corr-safe", argument: value}
        with pytest.raises(EvidencePrivacyError, match=argument):
            store.assurance_ledger().append(
                AssuranceEventType.OBSERVATION_RECORDED,
                _observation_payload(),
                **kwargs,
            )
        assert store.assurance_ledger().events() == ()
    finally:
        store.close()


def test_supplied_timestamp_is_validated_normalized_and_part_of_retry_identity(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.ledger import DuplicateEventConflictError

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        first = ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            _observation_payload(),
            correlation_id="corr-time",
            event_id="AE-time",
            timestamp="2026-08-14T01:02:03-05:00",
        )
        assert first.timestamp == "2026-08-14T06:02:03Z"

        assert ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            _observation_payload(),
            correlation_id="corr-time",
            event_id="AE-time",
            timestamp="2026-08-14T06:02:03Z",
        ) == first
        with pytest.raises(DuplicateEventConflictError):
            ledger.append(
                AssuranceEventType.OBSERVATION_RECORDED,
                _observation_payload(),
                correlation_id="corr-time",
                event_id="AE-time",
                timestamp="2026-08-14T06:02:04Z",
            )
        with pytest.raises(ValueError, match="timestamp"):
            ledger.append(
                AssuranceEventType.OBSERVATION_RECORDED,
                _observation_payload(),
                correlation_id="corr-bad-time",
                timestamp="2026-08-14 06:02:03",
            )
    finally:
        store.close()


def test_projection_failure_rolls_back_event_and_head(tmp_path) -> None:
    from daecore_core.sqlcipher.dbapi2 import IntegrityError

    from daecore.assurance.events import AssuranceEventType

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()

        conn = store._connection()
        conn.execute(
            "CREATE TEMP TRIGGER reject_projection BEFORE INSERT ON assurance_monitor_state "
            "BEGIN SELECT RAISE(ABORT, 'projection failed'); END"
        )
        with pytest.raises(IntegrityError, match="projection failed"):
            ledger.append(
                AssuranceEventType.OBSERVATION_RECORDED,
                _observation_payload(),
                correlation_id="corr-rollback",
            )
        assert ledger.events() == ()
        assert ledger.head().sequence == 0
        assert ledger.monitor_state('runtime.configuration.health') is None
        assert not conn.in_transaction
    finally:
        store.close()


def test_projection_rebuild_is_deterministic_and_chain_verified(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.ledger import LedgerIntegrityError

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.FINDING_OPENED,
            {
                "issue_key": "storage.encryption:global",
                "occurrence_id": "occ-storage-1",
                "health_id": "storage.encryption.health",
                "state": "open",
                "evidence_digest": "c" * 64,
            },
            correlation_id="corr-find",
        )
        expected = ledger.projection_digest()
        conn = store._connection()
        conn.execute("DELETE FROM assurance_findings")
        conn.commit()
        assert ledger.projection_digest() != expected
        with pytest.raises(LedgerIntegrityError, match="projection"):
            ledger.verify_projection_consistency()

        rebuilt = ledger.rebuild_projections()

        assert rebuilt == expected
        assert ledger.projection_digest() == expected
        assert ledger.findings()[0]["issue_key"] == "storage.encryption:global"
        assert ledger.verify_projection_consistency() == expected
    finally:
        store.close()


def test_a_full_proof_validates_each_event_once(tmp_path, monkeypatch) -> None:
    from daecore.assurance import events as event_schema
    from daecore.assurance.events import AssuranceEventType

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        for index in range(3):
            ledger.append(
                AssuranceEventType.OBSERVATION_RECORDED,
                {**_observation_payload(), "counts": {"checks": index}},
                correlation_id=f"corr-{index}",
            )
        events = len(ledger.events())
        validated = []
        validate = event_schema.validate_event_payload
        monkeypatch.setattr(
            event_schema, "validate_event_payload",
            lambda kind, payload, **options: validated.append(kind) or validate(kind, payload, **options),
        )
        # Validating payloads is most of a proof's cost, so the replay reuses
        # the events the chain check already decoded.
        ledger.verify_projection_consistency()
        assert len(validated) == events
        validated.clear()
        ledger.rebuild_projections()
        assert len(validated) == events
    finally:
        store.close()


def _heartbeat(*observations) -> dict[str, object]:
    return {
        "heartbeat_root": "b" * 64,
        "evaluation_count": len(observations),
        "window_started_at": "2026-01-01T00:00:00Z",
        "window_ended_at": "2026-01-01T00:05:00Z",
        "observations": [
            {"scope_ref": "global", "evaluated_at": "2026-01-01T00:05:00Z", "observation": observation}
            for observation in observations
        ],
    }


@pytest.mark.parametrize(
    "first_time, later_time",
    [
        ("2026-01-01T00:00:00Z", "2026-01-01T00:00:01.250000Z"),
        ("2026-01-01T00:00:00Z", "2026-01-01T01:00:00+01:00"),
        ("2026-01-01T00:00:00Z", None),
        (None, "2026-01-01T00:00:00Z"),
    ],
)
def test_a_repeated_observation_decodes_exactly_as_a_first_one(first_time, later_time) -> None:
    from daecore.assurance.events import (
        AssuranceEventType,
        RepeatedObservations,
        validate_event_payload,
    )

    def observation(time):
        return {**_observation_payload(), **({} if time is None else {"observed_at": time})}

    repeats = RepeatedObservations()
    kind = AssuranceEventType.OBSERVATION_HEARTBEAT
    validate_event_payload(kind, _heartbeat(observation(first_time)), repeats=repeats)
    later = _heartbeat(observation(later_time))
    assert validate_event_payload(kind, later, repeats=repeats) == validate_event_payload(kind, later)


@pytest.mark.parametrize(
    "observed_at, refusal",
    [
        ("not a time", "ValueError"),
        ("2026-01-01T00:00:00", "ValueError"),
        (None, "ValueError"),
        (5, "ValueError"),
        ("C:\\Users\\operator\\private.txt", "EvidencePrivacyError"),
        ("9" * 5000, "EvidencePrivacyError"),
    ],
)
def test_a_repeated_observation_still_has_its_time_checked(observed_at, refusal) -> None:
    from daecore.assurance.events import (
        AssuranceEventType,
        EvidencePrivacyError,
        RepeatedObservations,
        validate_event_payload,
    )

    expected = {"ValueError": ValueError, "EvidencePrivacyError": EvidencePrivacyError}[refusal]
    repeats = RepeatedObservations()
    kind = AssuranceEventType.OBSERVATION_HEARTBEAT
    first = {**_observation_payload(), "observed_at": "2026-01-01T00:00:00Z"}
    validate_event_payload(kind, _heartbeat(first), repeats=repeats)
    bad = _heartbeat({**_observation_payload(), "observed_at": observed_at})
    with pytest.raises(expected) as walked:
        validate_event_payload(kind, bad)
    with pytest.raises(expected) as repeated:
        validate_event_payload(kind, bad, repeats=repeats)
    assert str(repeated.value) == str(walked.value)


@pytest.mark.parametrize(
    "changed",
    [{"counts": {"prompt_text": 1}}, {"counts": {"checks": True}}, {"provider_version": 1}, {"body": "private"}],
)
def test_an_observation_with_other_facts_is_no_repeat(changed) -> None:
    from daecore.assurance.events import (
        AssuranceEventType,
        RepeatedObservations,
        validate_event_payload,
    )

    repeats = RepeatedObservations()
    kind = AssuranceEventType.OBSERVATION_HEARTBEAT
    validate_event_payload(kind, _heartbeat(_observation_payload()), repeats=repeats)
    with pytest.raises((TypeError, ValueError)):
        validate_event_payload(kind, _heartbeat({**_observation_payload(), **changed}), repeats=repeats)


def test_a_malformed_observation_is_refused_as_a_full_walk_refuses_it() -> None:
    from daecore.assurance.events import (
        AssuranceEventType,
        RepeatedObservations,
        validate_event_payload,
    )

    with pytest.raises(TypeError, match="must be a mapping"):
        validate_event_payload(
            AssuranceEventType.OBSERVATION_HEARTBEAT,
            _heartbeat(["not", "a", "mapping"]),
            repeats=RepeatedObservations(),
        )


def test_repeated_heartbeats_prove_exactly_as_a_full_walk(tmp_path) -> None:
    from datetime import UTC, datetime, timedelta

    from daecore.assurance.events import AssuranceEventType
    from daecore.time_utils import format_time
    from tests._helpers.raw_assurance import append_old_seal

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        start = datetime(2026, 1, 1, tzinfo=UTC)
        ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            _observation_payload(),
            correlation_id="corr-base",
            timestamp=format_time(start),
        )
        for days in range(1, 5):
            append_old_seal(store, [_observation_payload()], started_at=format_time(start),
                            ended_at=format_time(start + timedelta(days=days)))
        # Reading the events decodes each one in full; a proof reuses what it already validated.
        walked = ledger.events()
        heartbeats = [event for event in walked if event.event_type is AssuranceEventType.OBSERVATION_HEARTBEAT]
        assert len(heartbeats) >= 3, "the fixture must repeat its facts across heartbeats"
        _head, _digest, proved = ledger.verify_projection_consistency_boundary()
        assert proved == walked
    finally:
        store.close()


def test_tamper_and_truncation_are_detected_against_the_durable_head(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.ledger import LedgerIntegrityError

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        for index in range(2):
            ledger.append(
                AssuranceEventType.OBSERVATION_RECORDED,
                {**_observation_payload(), "counts": {"checks": index + 1}},
                correlation_id=f"corr-{index}",
            )
        conn = store._connection()
        conn.execute(
            "UPDATE assurance_ledger SET payload = ? WHERE sequence = 1",
            ('{"tampered":true}',),
        )
        conn.commit()
        with pytest.raises(LedgerIntegrityError, match="hash"):
            ledger.verify_integrity()

        conn.execute("DELETE FROM assurance_ledger")
        conn.commit()
        with pytest.raises(LedgerIntegrityError, match="head"):
            ledger.verify_integrity()
    finally:
        store.close()


def test_malformed_final_event_is_reported_as_ledger_integrity_failure(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.ledger import LedgerIntegrityError

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            _observation_payload(),
            correlation_id="corr-malformed",
        )
        connection = store._connection()
        connection.execute(
            "UPDATE assurance_ledger SET payload='not-json' WHERE sequence=1"
        )
        connection.commit()

        with pytest.raises(LedgerIntegrityError, match="event row"):
            ledger.verify_hot_integrity()
    finally:
        store.close()


def test_malformed_heartbeat_lineage_is_reported_as_integrity_failure(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.ledger import LedgerIntegrityError

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            _observation_payload(),
            correlation_id="corr-heartbeat-base",
            timestamp="2026-08-14T00:00:00Z",
        )
        ledger.record_heartbeat(
            _observation_payload(),
            timestamp="2026-08-14T00:01:00Z",
        )
        connection = store._connection()
        connection.execute(
            "UPDATE assurance_heartbeat_journal "
            "SET base_ledger_sequence='not-an-integer' WHERE sequence=1"
        )
        connection.commit()

        with pytest.raises(LedgerIntegrityError, match="heartbeat row"):
            ledger.verify_hot_integrity()
    finally:
        store.close()


def test_two_store_connections_serialize_concurrent_appends(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    bootstrap = _open(tmp_path)
    bootstrap.assurance_ledger().events()
    bootstrap.close()
    barrier = threading.Barrier(2)

    def worker(prefix: str) -> None:
        store = _open(tmp_path)
        try:
            ledger = store.assurance_ledger()
            barrier.wait(timeout=5)
            with operation_scope(
                "daecore.background.assurance_monitor",
                initiator=Initiator.SCHEDULER,
            ):
                for index in range(10):
                    ledger.append(
                        AssuranceEventType.OBSERVATION_RECORDED,
                        {**_observation_payload(), "counts": {"checks": index}},
                        event_id=f"AE-{prefix}-{index}",
                        correlation_id=f"corr-{prefix}",
                    )
        finally:
            store.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, ("a", "b")))

    verify = _open(tmp_path)
    try:
        ledger = verify.assurance_ledger()
        ledger.verify_integrity()
        assert [event.sequence for event in ledger.events()] == list(range(1, 21))
    finally:
        verify.close()


def test_every_projection_family_round_trips_and_survives_reopen(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType

    store = _open(tmp_path)
    ledger = store.assurance_ledger()
    events = (
        (
            AssuranceEventType.REPAIR_ADMITTED,
            {
                "work_id": "work-1",
                "recipe_id": "runtime.pointer.repair",
                "issue_key": "runtime.configuration:global",
                "occurrence_id": "occ-1",
                "state": "admitted",
                "attempt": 0,
                "evidence_digest": "e" * 64,
            },
        ),
        (
            AssuranceEventType.SCAN_STARTED,
            {"scan_id": "scan-1", "completeness": "running"},
        ),
        (
            AssuranceEventType.SCAN_PARTIAL,
            {"scan_id": "scan-1", "completeness": "partial", "reason_code": "provider_missing"},
        ),
        (
            AssuranceEventType.CHECKPOINT_CREATED,
            {
                "checkpoint_id": "checkpoint-1",
                "state": "created",
                "manifest_digest": "d" * 64,
            },
        ),
        (
            AssuranceEventType.BREACH_OPENED,
            {"issue_key": "ledger:global", "state": "open"},
        ),
        (
            AssuranceEventType.MONITOR_TRIGGERED,
            {
                "health_id": "runtime.configuration.health",
                "provider_id": "runtime.configuration.provider",
                "trigger_name": "configuration.changed",
                "state": "pending",
            },
        ),
    )
    for index, (event_type, payload) in enumerate(events):
        ledger.append(event_type, payload, correlation_id=f"corr-family-{index}")
    store.close()

    reopened = _open(tmp_path)
    try:
        ledger = reopened.assurance_ledger()
        ledger.verify_integrity()
        ledger.verify_projection_consistency()
        assert ledger.repairs()[0]["state"] == "admitted"
        assert ledger.scans()[0]["completeness"] == "partial"
        assert ledger.recovery_states()[0]["state"] == "created"
        assert ledger.breach_states()[0]["state"] == "open"
        assert ledger.schedule_states()[0]["state"] == "pending"
    finally:
        reopened.close()


def test_append_refuses_a_stale_or_forged_durable_tip(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.ledger import LedgerIntegrityError

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.OBSERVATION_RECORDED,
            _observation_payload(),
            correlation_id="corr-tip-1",
        )
        conn = store._connection()
        conn.execute(
            "UPDATE daecore_meta SET value='0' "
            "WHERE key='assurance_ledger_head_sequence'"
        )
        conn.commit()
        with pytest.raises(LedgerIntegrityError, match="head"):
            ledger.append(
                AssuranceEventType.OBSERVATION_RECORDED,
                _observation_payload(),
                correlation_id="corr-tip-2",
            )
        assert len(ledger.events()) == 1
    finally:
        store.close()


def test_recovery_applicability_latch_is_durable_and_rebuildable(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType

    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.RECOVERY_APPLICABILITY_LATCHED,
            {
                "state": "applicable",
                "reason_code": "first_restorable_state",
                "evidence_digest": "a" * 64,
            },
            correlation_id="corr-recovery-policy",
            event_id="event-recovery-policy",
            timestamp="2026-08-14T10:00:00Z",
        )
        first = ledger.recovery_policy()
        assert first is not None
        assert first["state"] == "applicable"
        assert first["latched_at"] == "2026-08-14T10:00:00Z"

        ledger.rebuild_projections()
        assert ledger.recovery_policy() == first
    finally:
        store.close()
