from __future__ import annotations

import hashlib
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class _Provider:
    provider_version = "1"

    def __init__(
        self,
        provider_id,
        *,
        outcome="pass",
        error=None,
        calls=None,
        deferred_events=(),
        scratch_bytes=0,
        moves=False,
    ):
        self.provider_id = provider_id
        self.outcome = outcome
        self.error = error
        self.calls = calls if calls is not None else []
        self.deferred_events = deferred_events
        self.scratch_bytes = scratch_bytes
        # Whether this check's own subject changes between its plan and the recheck.
        self.moves = moves

    def plan(self, health):
        from daecore.assurance.campaign import CampaignWorkPlan

        self.calls.append(("plan", health.health_id))
        return CampaignWorkPlan(
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            work_units=3,
            work_unit="artifacts",
            scratch_bytes=self.scratch_bytes,
            identity_digest=_digest(f"identity:{self.provider_id}"),
        )

    def observe_campaign(self, health, plan, advance):
        from daecore.assurance.providers import (
            ObservationVerdict,
            ProviderResult,
            digest_evidence,
        )

        self.calls.append(("observe", health.health_id))
        if self.error is not None:
            raise self.error
        advance(plan.work_units)
        verdict = ObservationVerdict(self.outcome)
        reason = "verified" if verdict is ObservationVerdict.PASS else "proof_failed"
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, {"artifacts": 3}),
            reason_code=reason,
            counts={"artifacts": 3},
            observed_at=datetime(2026, 8, 14, tzinfo=UTC),
            deferred_events=self.deferred_events,
            measures={"scanned": 7},
        )

    def identity_digest(self, _health):
        return _digest(f"identity:{self.provider_id}{':moved' if self.moves else ''}")


class _Store:
    def __init__(self):
        self.actions = []
        self.quiet = True

    def begin(self, scan_id, catalog_digest):
        self.actions.append(("begin", scan_id, catalog_digest))
        return "ledger-watermark"

    def ledger_unchanged(self, watermark):
        assert watermark == "ledger-watermark"
        return self.quiet

    def seal_observation(self, health, result, provider_version):
        from daecore.assurance.monitoring import HealthSnapshot

        self.actions.append(("observation", health.health_id))
        return HealthSnapshot(
            health_id=health.health_id,
            provider_id=health.provider_id,
            scope_ref="global",
            verdict=result.verdict,
            evidence_digest=result.evidence_digest,
            reason_code=result.reason_code,
            observed_at=result.observed_at,
            evaluated_at=result.observed_at,
            event_sequence=len(self.actions),
        )

    def seal_deferred(self, events):
        self.actions.append(("deferred", len(tuple(events))))

    def anchor(self):
        self.actions.append(("anchor",))

    def verify_integrity(self, _event_semantics):
        from daecore.assurance.integrity.proof import (
            IntegrityProof,
            IntegrityProofLevel,
            IntegrityProofVerdict,
        )

        self.actions.append(("integrity",))
        return IntegrityProof(
            IntegrityProofLevel.FULL,
            IntegrityProofVerdict.PASS,
            "full_integrity_verified",
        )

    def seal_terminal(self, scan, *, reason_code=None):
        self.actions.append(("terminal", scan.completeness.value, reason_code))

    def diagnostics(self, _proof, _catalog, *, absent=None):
        self.actions.append(("diagnostics", None if absent is None else tuple(sorted(absent.checks))))
        return {'findings': [], 'repairs': [], 'breaches': [], 'truncated': False}

class _Identity:
    def __init__(self, *values, parts=()):
        self.values = iter(values or ("a" * 64, "a" * 64))
        self.parts = parts

    def capture(self):
        return next(self.values)

    def changes(self, before, after):
        return self.parts if before != after else ()


def _runner(
    *,
    missing=(),
    errors=None,
    identity=None,
    store=None,
    deferred_events=(),
    scratch_bytes=0,
    moved=(),
    **runner_kwargs,
):
    from daecore.assurance.providers import ProviderRegistry
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.doctor.runner import CampaignRunner

    catalog = build_builtin_catalog()
    calls = []
    error_map = errors or {}
    providers = (
        _Provider(
            provider_id,
            error=error_map.get(provider_id),
            calls=calls,
            deferred_events=deferred_events,
            scratch_bytes=scratch_bytes,
            moves=provider_id in moved,
        )
        for provider_id in catalog.provider_ids
        if provider_id not in missing
    )
    return (
        CampaignRunner(
            catalog,
            ProviderRegistry(providers),
            store or _Store(),
            identity=identity or _Identity(),
            clock=iter(
                (
                    datetime(2026, 8, 14, tzinfo=UTC),
                    datetime(2026, 8, 14, tzinfo=UTC) + timedelta(seconds=1),
                )
            ).__next__,
            scan_id_factory=lambda: "DS-test",
            **runner_kwargs,
        ),
        catalog,
        calls,
    )


def test_complete_campaign_records_every_check_in_catalog_order_and_seals_one_integrity_proof() -> None:
    runner, catalog, calls = _runner()

    result = runner.run()

    expected = [
        health.health_id
        for health in sorted(
            catalog.health_contracts.values(),
            key=lambda item: (tuple(catalog.public_areas).index(item.area), item.health_id),
        )
    ]
    # Checks run at the same time, so they finish in any order; each runs once and the scan
    # records them in catalog order.
    observed = [health_id for action, health_id in calls if action == "observe"]
    assert sorted(observed) == sorted(expected)
    assert [record.health_id for record in result.scan.providers] == expected
    assert result.scan.completeness.value == "complete"
    assert runner.store.actions.count(("integrity",)) == 1
    assert not any(action[0] == "repair" for action in runner.store.actions)
    assert all(dict(record.counts) == {"artifacts": 3} for record in result.scan.providers)
    assert all(
        dict(check.counts) == {"artifacts": 3}
        for area in result.areas
        for check in area.checks
    )
    # How much each check scanned reaches the operator and the sealed
    # campaign records, though the routine observation never stores it.
    assert all(dict(record.measures) == {"scanned": 7} for record in result.scan.providers)
    assert all(
        check.as_dict()["measures"] == {"scanned": 7}
        for area in result.areas
        for check in area.checks
    )


def test_partial_campaign_seals_valid_observations_before_receipt() -> None:
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    missing = build_builtin_catalog().provider_ids[0]
    runner, catalog, _calls = _runner(missing=(missing,))

    result = runner.run()

    assert result.scan.completeness.value == "partial"
    assert result.completed is True
    assert result.evidence_persisted is True
    assert result.verdict.value == "failed"
    observed = [action[1] for action in runner.store.actions if action[0] == "observation"]
    expected_observed = [
        health.health_id
        for health in catalog.health_contracts.values()
        if health.provider_id != missing
    ]
    assert set(observed) == set(expected_observed)
    assert not any(action[0] == "repair" for action in runner.store.actions)


@pytest.mark.parametrize("what", ["subject", "check", "record"])
def test_changed_identity_invalidates_without_sealing_and_names_what_moved(what) -> None:
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    catalog = build_builtin_catalog()
    first = min(catalog.health_contracts.values(),
                key=lambda item: (tuple(catalog.public_areas).index(item.area), item.health_id))
    store = _Store()
    store.quiet = what != "record"
    runner, _catalog, _calls = _runner(
        identity=_Identity("a" * 64, "b" * 64, parts=("configuration",)) if what == "subject" else None,
        moved=(first.provider_id,) if what == "check" else (),
        store=store,
    )

    result = runner.run()

    # The shared subject, one check's own subject, or the assurance record: whichever moved is named.
    assert result.scan.changed == {
        "subject": ("configuration",), "check": (first.health_id,), "record": ("assurance_record",),
    }[what]
    assert result.as_dict()["scan"]["changed"] == list(result.scan.changed)
    assert result.scan.completeness.value == "invalidated"
    assert result.completed is False
    assert result.evidence_persisted is False
    assert not any(
        action[0] in {"observation", "repair", "anchor"}
        for action in runner.store.actions
    )
    assert runner.store.actions[-1] == (
        "terminal",
        "invalidated",
        "subject_identity_changed",
    )


@pytest.mark.parametrize("lock_fault", [False, True], ids=["crash", "lock-fault"])
def test_provider_crash_is_partial_and_does_not_create_success_shaped_evidence(lock_fault) -> None:
    from daecore._exclusive_lock import ExecutionQueueLockError
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    failed = build_builtin_catalog().provider_ids[0]
    # A failed lock is the operator's to repair, so it keeps its own code rather than reading as a broken check.
    error = ExecutionQueueLockError("native", 13, 5) if lock_fault else RuntimeError("boom")
    runner, _catalog, _calls = _runner(errors={failed: error})

    result = runner.run()

    record = next(item for item in result.scan.providers if item.provider_id == failed)
    assert result.scan.completeness.value == "partial"
    assert record.terminal.value == "failed"
    assert record.evidence_digest is None
    assert record.reason_code == ("execution_queue_lock_failed" if lock_fault else "provider_crashed")
    assert not any(
        action == ("observation", record.health_id) for action in runner.store.actions
    )


def test_unavailable_model_proof_keeps_independent_results_and_retry_action() -> None:
    from daecore.assurance.providers import ObservationUnavailable
    from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND

    missing = 'models.inference.provider'
    detail = 'corpus-embedder: Available GPU memory is below the estimated requirement for this batch.'
    runner, catalog, _calls = _runner(errors={missing: ObservationUnavailable(
        'model_probe_unavailable', details=(detail,),
    )})
    result = runner.run()
    record = next(item for item in result.scan.providers if item.provider_id == missing)
    check = next(check for area in result.areas for check in area.checks
                 if check.check_id == record.health_id)
    assert result.scan.completeness.value == 'partial'
    assert result.verdict.value == 'failed'
    assert not check.available and not record.counts and record.evidence_digest is None
    assert record.terminal.value == 'missing' and check.details == (detail,)
    assert 'run `daecore doctor` again' in check.action
    assert MODEL_REPAIR_COMMAND not in check.action
    observed = {action[1] for action in runner.store.actions if action[0] == 'observation'}
    assert observed == {health.health_id for health in catalog.health_contracts.values()
                        if health.provider_id != missing}


def test_keyboard_interrupt_seals_interrupted_receipt_without_evidence_or_repair() -> None:
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    interrupted = build_builtin_catalog().provider_ids[0]
    runner, _catalog, _calls = _runner(errors={interrupted: KeyboardInterrupt()})

    result = runner.run()

    assert result.scan.completeness.value == "interrupted"
    assert result.completed is False
    assert result.evidence_persisted is False
    assert all(record.evidence_digest is None for record in result.scan.providers)
    assert not any(
        action[0] in {"observation", "repair", "anchor"}
        for action in runner.store.actions
    )
    assert runner.store.actions[-1] == (
        "terminal",
        "interrupted",
        "operator_interrupted",
    )


def test_progress_counts_the_checks_after_all_plans_and_says_when_the_results_are_saved() -> None:
    runner, catalog, calls = _runner()
    progress_calls = []

    class Progress:
        @contextmanager
        def checks(self, total):
            assert all(action == "plan" for action, _health_id in calls)
            progress_calls.append(("checks", total))
            yield self
            progress_calls.append(("checked",))

        def saving(self):
            assert not any(action[0] == "observation" for action in runner.store.actions)
            progress_calls.append(("saving",))

        def begin(self, health, plan):
            from types import SimpleNamespace

            progress_calls.append(("begin", health.health_id))
            return SimpleNamespace(update=lambda done: progress_calls.append(("update", done)),
                                   end=lambda: progress_calls.append(("end", health.health_id)))

    runner.run(progress=Progress())

    # Told how many checks will run, not their work units, which differ in kind.
    assert progress_calls[0] == ("checks", len(catalog.health_contracts))
    assert progress_calls[-2:] == [("checked",), ("saving",)]
    began = [call[1] for call in progress_calls if call[0] == "begin"]
    assert sorted(began) == sorted(health.health_id for health in catalog.ordered_health_contracts)
    # Every check that began also ended, so its time is known.
    assert sorted(call[1] for call in progress_calls if call[0] == "end") == sorted(began)
    # Each check counts its own work units, not the campaign's running total.
    assert {call[1] for call in progress_calls if call[0] == "update"} == {3}


def test_deferred_provider_events_seal_before_campaign_receipt() -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.providers import DeferredAssuranceEvent

    event = DeferredAssuranceEvent(
        AssuranceEventType.CHECKPOINT_VERIFIED,
        {
            "checkpoint_id": "managed-1",
            "state": "verified",
            "evidence_digest": "e" * 64,
        },
        correlation_id="checkpoint-managed-1",
    )
    runner, catalog, _calls = _runner(deferred_events=(event,))

    runner.run()

    deferred = ("deferred", len(catalog.health_contracts))
    assert deferred in runner.store.actions
    assert runner.store.actions.index(deferred) < next(
        index
        for index, action in enumerate(runner.store.actions)
        if action[0] == "terminal"
    )


def test_insufficient_scratch_fails_before_any_provider_runs() -> None:
    runner, catalog, calls = _runner(
        scratch_bytes=1,
        scratch_capacity=lambda: 0,
    )

    result = runner.run()

    assert result.scan.completeness.value == "interrupted"
    assert result.evidence_persisted is False
    assert not [item for item in calls if item[0] == "observe"]
    # Each check retains its own prerequisite; the campaign blocker explains
    # why none of those observations could be sealed.
    assert all(
        record.reason_code == "insufficient_scratch_space"
        for record in result.scan.providers
    )
    assert result.blocker['reason_code'] == 'event_semantics_unverified'
    assert len(result.scan.providers) == len(catalog.health_contracts)
    assert not any(action[0] == "repair" for action in runner.store.actions)
    assert runner.store.actions[-1] == (
        "terminal",
        "interrupted",
        "event_semantics_unverified",
    )


def test_receipt_write_failure_returns_interrupted_unsealed_result() -> None:
    class FailingStore(_Store):
        def seal_observation(self, health, result, provider_version):
            raise OSError("ledger unavailable")

    runner, _catalog, _calls = _runner(store=FailingStore())

    result = runner.run()

    assert result.scan.completeness.value == "interrupted"
    assert result.completed is False
    assert result.evidence_persisted is False
    assert all(record.verdict is not None for record in result.scan.providers)
    assert result.blocker['reason_code'] == 'proof_persistence_failed'
    assert not any(action[0] == "repair" for action in runner.store.actions)
    assert runner.store.actions[-1] == (
        "terminal",
        "interrupted",
        "proof_persistence_failed",
    )


def test_scratch_shortage_does_not_skip_independent_checks() -> None:
    runner, catalog, calls = _runner(scratch_capacity=lambda: 0)
    recovery_id = 'recovery.checkpoints.provider'
    runner.providers.require(recovery_id).scratch_bytes = 1

    result = runner.run()

    expected = {h.health_id for h in catalog.health_contracts.values() if h.provider_id != recovery_id}
    assert {health_id for action, health_id in calls if action == 'observe'} == expected
    assert result.scan.completeness.value == 'partial'
    assert result.verdict.value == 'failed'
    assert next(r for r in result.scan.providers if r.provider_id == recovery_id).reason_code == 'insufficient_scratch_space'


def test_campaign_proof_set_is_exactly_the_registered_health_catalog() -> None:
    # Doctor completeness derives from the real provider set: there is no
    # synthetic proof injected beside the catalog to force a red result.
    runner, catalog, _calls = _runner()

    result = runner.run()

    assert result.scan.completeness.value == "complete"
    assert [record.health_id for record in result.scan.providers] == [
        health.health_id for health in catalog.ordered_health_contracts
    ]
    assert all(
        record.terminal.value != "missing" for record in result.scan.providers
    )


def test_failed_final_integrity_proof_keeps_independent_observations():
    from daecore.assurance.integrity.proof import (
        IntegrityProof,
        IntegrityProofLevel,
        IntegrityProofVerdict,
    )

    class FailedIntegrity(_Store):
        def verify_integrity(self, _events):
            return IntegrityProof(IntegrityProofLevel.FULL, IntegrityProofVerdict.FAIL, 'checkpoint_signature_invalid')

    runner, _catalog, _calls = _runner(store=FailedIntegrity())
    result = runner.run()
    checks = {check.check_id: check for area in result.areas for check in area.checks}
    assert result.verdict.value == 'failed' and not result.evidence_persisted
    assert result.scan.seal_digest is None
    assert checks['monitoring.repair.health'].reason_code == 'checkpoint_signature_invalid'
    assert checks['monitoring.repair.health'].verdict.value == 'failed'
    assert checks['runtime.configuration.health'].verdict.value == 'pass'
    assert checks['models.inference.health'].verdict.value == 'pass'


@pytest.mark.parametrize('boundary', ['subject', 'provider', 'ledger', 'invalidation_receipt'])
def test_unverifiable_observations_never_survive_as_passes(boundary, monkeypatch):
    runner, _catalog, _calls = _runner()

    def unavailable(*_args, **_kwargs):
        raise OSError('identity cannot be read')

    if boundary == 'subject':
        calls = 0
        def capture():
            nonlocal calls
            calls += 1
            if calls == 2:
                unavailable()
            return 'a' * 64
        monkeypatch.setattr(runner.identity, 'capture', capture)
    elif boundary == 'provider':
        monkeypatch.setattr(runner.providers.require('models.inference.provider'), 'identity_digest', unavailable)
    elif boundary == 'ledger':
        monkeypatch.setattr(runner.store, 'ledger_unchanged', unavailable)
    else:
        runner.identity = _Identity('a' * 64, 'b' * 64)
        monkeypatch.setattr(runner.store, 'seal_terminal', unavailable)
    result = runner.run()
    assert result.verdict.value == 'failed'
    assert not result.evidence_persisted and result.scan.seal_digest is None
    assert all(not check.available and check.evidence_digest is None
               for area in result.areas for check in area.checks)
    assert not any(action[0] == 'observation' for action in runner.store.actions)
    recovered, _, _ = _runner()
    assert recovered.run().evidence_persisted


@pytest.mark.parametrize('boundary', ['begin', 'anchor', 'seal_terminal', 'diagnostics'])
def test_publication_failure_keeps_valid_observations_and_next_campaign_recovers(boundary, monkeypatch):
    runner, _catalog, calls = _runner()
    def unavailable(*_args, **_kwargs):
        raise OSError('evidence storage unavailable')
    monkeypatch.setattr(runner.store, boundary, unavailable)
    result = runner.run()
    assert result.verdict.value == 'failed' and not result.evidence_persisted
    assert result.scan.seal_digest is None and result.blocker is not None
    assert len([call for call in calls if call[0] == 'observe']) == 27
    assert all(check.available and check.verdict.value == 'pass'
               for area in result.areas for check in area.checks)
    monkeypatch.undo()
    recovered, _, _ = _runner(store=runner.store)
    assert recovered.run().evidence_persisted


def _around(runner, provider_id, around, *, on_caller=False):
    """Run ``around(observe)`` in place of one check's observation."""
    provider = runner.providers.require(provider_id)
    observe_campaign = provider.observe_campaign
    provider.on_caller = on_caller

    def observed(health, plan, advance):
        return around(lambda: observe_campaign(health, plan, advance))

    provider.observe_campaign = observed


def test_independent_checks_run_at_the_same_time() -> None:
    import threading

    runner, _catalog, _calls = _runner()
    meeting = threading.Barrier(2, timeout=10)

    def meet(observe):
        # Run one after the other, the first would wait out the barrier and fail.
        meeting.wait()
        return observe()

    for provider_id in ("storage.encryption.provider", "storage.integrity-signals.provider"):
        _around(runner, provider_id, meet)

    result = runner.run()

    assert {record.terminal.value for record in result.scan.providers} == {"observed"}


def test_a_check_on_the_caller_runs_on_the_calling_thread_one_at_a_time() -> None:
    import threading

    runner, _catalog, _calls = _runner()
    seen = {}

    def noting(name):
        def around(observe):
            seen[name] = threading.get_ident()
            return observe()

        return around

    _around(runner, "models.inference.provider", noting("models"), on_caller=True)
    _around(runner, "monitoring.repair.provider", noting("caller"), on_caller=True)
    _around(runner, "storage.encryption.provider", noting("free"))

    runner.run()

    # Ctrl-C reaches a check here, so a model probe's process is stopped with it.
    assert seen["models"] == seen["caller"] == threading.get_ident() != seen["free"]


def test_a_check_needing_scratch_runs_on_the_calling_thread() -> None:
    import threading

    runner, _catalog, _calls = _runner(scratch_bytes=1)
    threads = set()
    for provider_id in ("storage.encryption.provider", "recovery.checkpoints.provider"):
        _around(runner, provider_id, lambda observe: threads.add(threading.get_ident()) or observe())

    runner.run()

    # Each takes its turn here, so the scratch they need is never needed at once.
    assert threads == {threading.get_ident()}


def test_each_check_runs_in_the_callers_context() -> None:
    import contextvars

    marker = contextvars.ContextVar("marker", default=None)
    runner, _catalog, _calls = _runner()
    seen = []
    _around(runner, "storage.encryption.provider", lambda observe: seen.append(marker.get()) or observe())

    token = marker.set("doctor")
    try:
        runner.run()
    finally:
        marker.reset(token)

    assert seen == ["doctor"]


def test_an_interrupt_returns_without_waiting_for_a_running_check() -> None:
    import threading
    import time

    runner, _catalog, _calls = _runner()
    started, release = threading.Event(), threading.Event()

    def stuck(observe):
        started.set()
        release.wait(30)
        return observe()

    def interrupt(_observe):
        assert started.wait(10)
        raise KeyboardInterrupt

    _around(runner, "storage.encryption.provider", stuck)
    _around(runner, "monitoring.repair.provider", interrupt, on_caller=True)
    began = time.monotonic()
    try:
        result = runner.run()
    finally:
        release.set()

    assert time.monotonic() - began < 10
    assert result.scan.completeness.value == "interrupted"


def test_an_interrupt_while_workers_are_starting_leaves_no_check_to_start_later(monkeypatch) -> None:
    import threading

    runner, catalog, calls = _runner()
    first = catalog.ordered_health_contracts[0]
    running, release = threading.Event(), threading.Event()

    def held(observe):
        running.set()
        release.wait(30)
        return observe()

    _around(runner, first.provider_id, held)
    workers, start = [], threading.Thread.start

    def interrupted_second_start(thread):
        if thread.name.startswith("daecore-doctor-check"):
            workers.append(thread)
            if len(workers) == 2:
                assert running.wait(10)
                raise KeyboardInterrupt
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", interrupted_second_start)
    try:
        result = runner.run()
    finally:
        release.set()

    assert result.scan.completeness.value == "interrupted"
    # The check already running may finish. Its worker then ends instead of taking the next one.
    workers[0].join(10)
    assert not workers[0].is_alive()
    assert [health_id for call, health_id in calls if call == "observe"] == [first.health_id]
