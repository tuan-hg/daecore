from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


class StubProvider:
    provider_version = "1"

    def __init__(self, provider_id, result=None, error: Exception | None = None):
        self.provider_id = provider_id
        self.result = result
        self.error = error
        self.calls = 0

    def observe(self, _health):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result


def _catalog(*, fast_cadence=10.0, slow_cadence=30.0, freshness=None):
    from daecore.assurance.catalog import AssuranceCatalog
    from daecore.assurance.contracts import (
        ApplicabilityPolicy,
        AssuranceArea,
        CapabilityContract,
        DoctorRequirement,
        EvidencePrivacyClass,
        FindingPolicy,
        FreshnessPolicy,
        HealthContract,
        MonitorPolicy,
        StandardEvidencePolicy,
    )

    capability = CapabilityContract(
        capability_id="test.feature",
        owner="tests",
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id="test.provider.fast",
        entrypoint_refs=(),
        persisted_authority_refs=(),
    )
    evidence_freshness = freshness or FreshnessPolicy(60.0, 30.0, 20.0)

    def health(suffix, cadence):
        return HealthContract(
            health_id=f"test.health.{suffix}",
            capability_id=capability.capability_id,
            owner=capability.owner,
            public_name=f"Test {suffix}",
            area=AssuranceArea.RUNTIME_CONFIGURATION,
            provider_id=f"test.provider.{suffix}",
            standard_evidence=StandardEvidencePolicy.PERSISTED,
            doctor_requirement=DoctorRequirement.REQUIRED,
            monitor_policy=MonitorPolicy(cadence, (f"test.{suffix}.changed",)),
            freshness=evidence_freshness,
            finding_policy=FindingPolicy(f"test.{suffix}"),
            repair_recipe_ids=(),
            privacy_class=EvidencePrivacyClass.CONTENT_FREE,
        )

    health_contracts = (health("fast", fast_cadence), health("slow", slow_cadence))
    return AssuranceCatalog.build(
        capabilities=(capability,),
        health_contracts=health_contracts,
        provider_ids=tuple(item.provider_id for item in health_contracts),
        recipe_ids=(),
    )


def _clock(start=None):
    current = [start or datetime(2026, 8, 14, tzinfo=UTC)]
    return current, lambda: current[0]


def _open(tmp_path):
    from daecore.storage.meta_store import open_meta_store

    return open_meta_store(tmp_path, b"m" * 32)


def _pass_result(digest="a" * 64):
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    return ProviderResult(ObservationVerdict.PASS, evidence_digest=digest)


def _registry(*providers):
    from daecore.assurance.providers import ProviderRegistry

    return ProviderRegistry(providers)


def test_integrity_owner_runs_when_observation_persistence_fails(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    class Owner:
        def __init__(self):
            self.calls = []

        def reconcile_observation(self, **kwargs):
            self.calls.append(kwargs)

    owner = Owner()
    provider = StubProvider(
        "test.provider.fast",
        ProviderResult(
            ObservationVerdict.FAIL,
            "f" * 64,
            reason_code="assurance_integrity_failed",
        ),
    )
    store = _open(tmp_path)
    try:
        monitor = AssuranceMonitor(
            _catalog(),
            _registry(provider),
            store.assurance_ledger(),
            integrity_owner=owner,
        )
        monkeypatch.setattr(
            monitor,
            "_persist_result",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("meta store unwritable")
            ),
        )

        with pytest.raises(RuntimeError, match="meta store unwritable"):
            monitor.run_health("test.health.fast")

        assert len(owner.calls) == 1
        assert owner.calls[0]["health_id"] == "test.health.fast"
        assert owner.calls[0]["result"].reason_code == "assurance_integrity_failed"
    finally:
        store.close()


def test_each_declared_cadence_is_scheduled_independently(tmp_path) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor

    catalog = _catalog(fast_cadence=10.0, slow_cadence=30.0)
    providers = _registry(
        StubProvider("test.provider.fast", _pass_result()),
        StubProvider("test.provider.slow", _pass_result("b" * 64)),
    )
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        monitor = AssuranceMonitor(catalog, providers, store.assurance_ledger(), clock=clock)
        assert monitor.due_health_ids() == ("test.health.fast", "test.health.slow")
        assert {item.health_id for item in monitor.run_due()} == {
            "test.health.fast",
            "test.health.slow",
        }

        now[0] += timedelta(seconds=15)
        assert monitor.due_health_ids() == ("test.health.fast",)
    finally:
        store.close()


def test_a_slow_check_that_does_not_pass_is_repeated_sooner_until_it_does(tmp_path) -> None:
    """Its next run is what ends a false alarm, which can refuse every read meanwhile, also after a restart."""
    from dataclasses import replace

    from daecore.assurance.catalog import AssuranceCatalog
    from daecore.assurance.contracts import MonitorPolicy
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    base = _catalog()
    slow = replace(base.health_contracts["test.health.slow"], monitor_policy=MonitorPolicy(3600.0, retry_seconds=300.0))
    catalog = AssuranceCatalog.build(
        capabilities=tuple(base.capabilities.values()), health_contracts=(slow,),
        provider_ids=base.provider_ids, recipe_ids=())
    provider = StubProvider(slow.provider_id, ProviderResult(
        ObservationVerdict.FAIL, evidence_digest="c" * 64, reason_code="broken"))
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        def monitor():
            return AssuranceMonitor(catalog, _registry(provider), store.assurance_ledger(), clock=clock)

        running = monitor()
        running.run_due()
        now[0] += timedelta(seconds=299)
        assert running.due_health_ids() == monitor().due_health_ids() == ()
        now[0] += timedelta(seconds=1)
        assert running.due_health_ids() == monitor().due_health_ids() == (slow.health_id,)

        provider.result = _pass_result()
        running.run_due()
        now[0] += timedelta(seconds=3599)
        assert running.due_health_ids() == monitor().due_health_ids() == ()
        now[0] += timedelta(seconds=1)
        assert running.due_health_ids() == monitor().due_health_ids() == (slow.health_id,)
    finally:
        store.close()


class CostlyProvider(StubProvider):
    """A passing check that takes ``cost`` seconds of the monitor's clock."""

    def __init__(self, provider_id, now, cost):
        super().__init__(provider_id, _pass_result())
        self.now, self.cost = now, cost

    def observe(self, health):
        self.now[0] += timedelta(seconds=self.cost)
        return super().observe(health)


def test_a_pass_runs_due_checks_until_its_budget_is_spent(tmp_path) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor

    now, clock = _clock()
    fast = CostlyProvider("test.provider.fast", now, 0.4)
    slow = CostlyProvider("test.provider.slow", now, 0.4)
    store = _open(tmp_path)
    try:
        monitor = AssuranceMonitor(_catalog(), _registry(fast, slow), store.assurance_ledger(), clock=clock)

        # A budget of 0 runs exactly one check; the other waits for the next pass.
        assert [item.health_id for item in monitor.run_due(budget_seconds=0)] == ["test.health.fast"]
        assert [item.health_id for item in monitor.run_due(budget_seconds=0)] == ["test.health.slow"]
        now[0] += timedelta(seconds=31)
        # Both fit a one-second budget, so they share one pass.
        assert len(monitor.run_due(budget_seconds=1.0)) == 2
        now[0] += timedelta(seconds=31)
        fast.cost = 1.5
        # The check that fell due first spends the budget, so the pass ends after it.
        assert len(monitor.run_due(budget_seconds=1.0)) == 1
        with pytest.raises(ValueError, match="budget_seconds cannot be negative"):
            monitor.run_due(budget_seconds=-1)
    finally:
        store.close()


def test_when_passes_cannot_keep_up_every_check_still_takes_its_turn(tmp_path) -> None:
    """More checks fall due than one-check passes can run: each still runs in
    turn, the one that fell due longest ago first, and none is left behind."""
    from daecore.assurance.monitoring import AssuranceMonitor

    now, clock = _clock()
    fast = StubProvider("test.provider.fast", _pass_result())
    slow = StubProvider("test.provider.slow", _pass_result("b" * 64))
    store = _open(tmp_path)
    try:
        # Each falls due every 5 s, and a one-check pass runs every 5 s.
        monitor = AssuranceMonitor(_catalog(fast_cadence=5.0, slow_cadence=5.0), _registry(fast, slow),
                                   store.assurance_ledger(), clock=clock)
        for _ in range(10):
            monitor.run_due(budget_seconds=0)
            now[0] += timedelta(seconds=5)

        assert (fast.calls, slow.calls) == (5, 5)
    finally:
        store.close()


def test_saving_the_settings_file_rechecks_it_on_the_next_pass(tmp_path) -> None:
    """The person saves daecore.toml while Daecore runs: its check re-runs on the
    next pass instead of waiting up to its five-minute timer."""
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.daemon.assurance_provider.settings_file import SettingsFileProvider

    home = tmp_path / "home"
    home.mkdir()
    settings = home / "daecore.toml"
    settings.write_text("schema_version = 2\n", encoding="utf-8")
    now = [datetime(2026, 8, 14, tzinfo=UTC)]

    def clock():
        # A real clock has moved on by every reading; one that stands still hides ordering faults.
        now[0] += timedelta(milliseconds=1)
        return now[0]

    store = _open(tmp_path)
    try:
        monitor = AssuranceMonitor(build_builtin_catalog(), _registry(SettingsFileProvider(home, clock=clock)),
                                   store.assurance_ledger(), clock=clock)
        assert monitor.run_health("runtime.settings.health").verdict is ObservationVerdict.PASS
        now[0] += timedelta(seconds=10)
        assert "runtime.settings.health" not in monitor.due_health_ids()

        settings.write_text("schema_version = 2\n[old_table]\nvalue = 1\n", encoding="utf-8")

        assert monitor.due_health_ids()[0] == "runtime.settings.health"
        changed = monitor.current_evidence(monitor.recorded_snapshot("runtime.settings.health"))
        assert (changed.verdict, changed.reason_code) == (ObservationVerdict.WARN, "evidence_changed")
        recheck = monitor.run_due(budget_seconds=0)[0]
        assert (recheck.health_id, recheck.reason_code) == ("runtime.settings.health", "configuration_keys_ignored")
        assert "runtime.settings.health" not in monitor.due_health_ids()
    finally:
        store.close()


def test_a_newly_started_service_rechecks_the_installed_program_at_once(tmp_path) -> None:
    """An update replaces the program and its model files while the service is
    stopped. The new service checks them on its first pass; every other check
    carries on with the timer the stopped service left."""
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    catalog = build_builtin_catalog()
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        providers = _registry(*(
            StubProvider(health.provider_id, _pass_result()) for health in catalog.health_contracts.values()))
        stopped = AssuranceMonitor(catalog, providers, store.assurance_ledger(), clock=clock)
        stopped.run_due()
        assert stopped.due_health_ids() == ()
        now[0] += timedelta(seconds=5)

        started = AssuranceMonitor(catalog, providers, store.assurance_ledger(), clock=clock)

        assert set(started.due_health_ids()) == {
            "models.acceleration.health", "models.inference.health", "runtime.configuration.health"}
        started.run_due()
        assert started.due_health_ids() == ()
    finally:
        store.close()


def test_a_watch_dates_a_change_from_the_checks_last_look(tmp_path) -> None:
    from daecore.assurance.campaign import SubjectWatch

    now, clock = _clock()
    watched = tmp_path / "state.json"
    watch = SubjectWatch(clock)
    # Nothing to compare before the check has looked once.
    assert watch.evidence_changed_at() is None
    watch.look((watched,))
    looked = now[0]
    now[0] += timedelta(seconds=30)
    assert watch.evidence_changed_at() is None

    watched.write_text("{}", encoding="utf-8")
    now[0] += timedelta(seconds=30)

    # Never a time after the asker's own clock reading, which the monitor would refuse.
    assert watch.evidence_changed_at() == looked
    watch.look((watched,))
    assert watch.evidence_changed_at() is None
    watched.write_text("{} ", encoding="utf-8")
    # Each look starts again: a later change is not dated from the first one.
    assert watch.evidence_changed_at() == looked + timedelta(seconds=60)


def test_every_builtin_check_stays_fresh_under_the_daemon_pass_budget(tmp_path) -> None:
    """The daemon's passes keep every built-in check's evidence fresh, so a
    catalog that grows past what they can run, or a timer whose freshness
    limit it outgrows, fails here."""
    from daecore.assurance.contracts import ApplicabilityPolicy
    from daecore.assurance.intent import ActivationIntent, CapabilityIntentRecord, IntentRegistry
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.daemon_process.services import (
        ASSURANCE_MONITOR_PASS_BUDGET_SECONDS,
        ASSURANCE_MONITOR_POLL_SECONDS,
    )

    catalog = build_builtin_catalog()
    now, clock = _clock()
    # Every optional feature is in use, so every check runs and spends its share of a pass.
    intents = IntentRegistry(1, {
        capability.capability_id: CapabilityIntentRecord(
            capability.capability_id, ActivationIntent.ENABLED, "operator_enabled", "test", "1",
            "2026-08-14T00:00:00Z", 1)
        for capability in catalog.capabilities.values()
        if capability.applicability is not ApplicabilityPolicy.REQUIRED
    }, ())
    # A deliberately slow estimate of each check's quick observation: model
    # and store probes take most of a pass, the others a little of it.
    heavy = ("index.", "memory.", "models.", "recovery.", "storage.")
    providers = {
        health.provider_id: CostlyProvider(
            health.provider_id, now, 0.8 if health.health_id.startswith(heavy) else 0.1)
        for health in catalog.health_contracts.values()
    }
    store = _open(tmp_path)
    try:
        monitor = AssuranceMonitor(catalog, _registry(*providers.values()), store.assurance_ledger(),
                                   intents=intents, clock=clock)
        monitor.run_due()
        checked = {health_id: now[0] for health_id in catalog.health_contracts}
        longest = dict.fromkeys(catalog.health_contracts, 0.0)
        read_stale = set()
        end = now[0] + timedelta(hours=2)
        while now[0] < end:
            now[0] += timedelta(seconds=ASSURANCE_MONITOR_POLL_SECONDS)
            # Evidence is oldest just before a pass; none may read stale then.
            read_stale.update(
                health_id for health_id in catalog.health_contracts
                if monitor.snapshot(health_id).reason_code in {"evidence_stale_grace", "evidence_stale"}
            )
            for snapshot in monitor.run_due(budget_seconds=ASSURANCE_MONITOR_PASS_BUDGET_SECONDS):
                gap = (now[0] - checked[snapshot.health_id]).total_seconds()
                longest[snapshot.health_id] = max(longest[snapshot.health_id], gap)
                checked[snapshot.health_id] = now[0]
        for health_id, at in checked.items():
            longest[health_id] = max(longest[health_id], (now[0] - at).total_seconds())

        stale = {
            health_id: round(gap)
            for health_id, gap in longest.items()
            if gap > catalog.health_contracts[health_id].freshness.max_age_seconds
        }
        assert stale == {}
        assert read_stale == set()
        # Every check really ran, so each spent its share of the budget.
        assert [provider_id for provider_id, provider in providers.items() if not provider.calls] == []
    finally:
        store.close()


def test_a_replaced_subject_reads_pending_and_takes_the_next_slot_without_starving_others(tmp_path) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict

    class ReplacedSubject(StubProvider):
        changed_at = None

        def evidence_changed_at(self, _counts, _reason_code):
            return self.changed_at

    fast = StubProvider("test.provider.fast", _pass_result())
    slow = ReplacedSubject("test.provider.slow", _pass_result("b" * 64))
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        monitor = AssuranceMonitor(_catalog(), _registry(fast, slow), store.assurance_ledger(), clock=clock)
        monitor.run_due()
        now[0] += timedelta(seconds=15)
        slow.changed_at = now[0] - timedelta(seconds=5)

        # Only the fast check is due by cadence; the replaced subject goes first.
        assert monitor.due_health_ids() == ("test.health.slow", "test.health.fast")
        recorded = monitor.recorded_snapshot("test.health.slow")
        pending = monitor.current_evidence(recorded)
        assert (pending.verdict, pending.reason_code) == (ObservationVerdict.WARN, "evidence_changed")
        overdue = monitor.current_evidence(recorded, now=slow.changed_at + timedelta(seconds=91))
        assert (overdue.verdict, overdue.reason_code) == (ObservationVerdict.FAIL, "evidence_recheck_overdue")

        assert [item.health_id for item in monitor.run_due(budget_seconds=0)] == ["test.health.slow"]
        # Publications keep arriving: the next slot still goes to ordinary due work.
        assert monitor.due_health_ids() == ("test.health.fast", "test.health.slow")
        slow.changed_at = None
        assert monitor.current_evidence(monitor.recorded_snapshot("test.health.slow")).verdict is (
            ObservationVerdict.PASS
        )
    finally:
        store.close()


def test_missing_required_provider_fails_immediately_and_opens_finding(tmp_path) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict

    catalog = _catalog()
    store = _open(tmp_path)
    try:
        monitor = AssuranceMonitor(catalog, _registry(), store.assurance_ledger())
        result = monitor.run_health("test.health.fast")

        assert result.verdict is ObservationVerdict.FAIL
        assert result.reason_code == "provider_missing"
        assert store.assurance_ledger().monitor_states()[0]["verdict"] == "fail"
        finding = store.assurance_ledger().findings()[0]
        assert finding["issue_key"] == "test.fast:global"
        assert finding["state"] == "open"
    finally:
        store.close()


def test_non_green_observation_routes_only_after_finding_is_durable(tmp_path) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor
    catalog = _catalog()
    store = _open(tmp_path)
    ledger = store.assurance_ledger()
    calls: list[tuple[str, str, str, str]] = []

    class RecordingRepairEngine:
        def admit_automatic(
            self,
            *,
            issue_key,
            occurrence_id,
            health_id,
            reason_code,
            scope_ref,
        ):
            assert any(
                row["occurrence_id"] == occurrence_id
                for row in ledger.findings()
            )
            calls.append(
                (issue_key, occurrence_id, health_id, reason_code)
            )
            return ()

    try:
        monitor = AssuranceMonitor(
            catalog,
            _registry(),
            ledger,
            repair_engine=RecordingRepairEngine(),
        )
        monitor.run_health("test.health.fast")

        assert len(calls) == 1
        assert calls[0][0] == "test.fast:global"
        assert calls[0][2:] == ("test.health.fast", "provider_missing")
    finally:
        store.close()


def test_sealing_evidence_does_not_admit_repairs_but_monitoring_does(tmp_path) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor
    catalog = _catalog()
    store = _open(tmp_path)
    calls: list[str] = []

    class RecordingRepairEngine:
        def admit_automatic(self, **kwargs):
            calls.append(kwargs["health_id"])
            return ()

    try:
        monitor = AssuranceMonitor(
            catalog,
            _registry(),
            store.assurance_ledger(),
            repair_engine=RecordingRepairEngine(),
        )
        from daecore.assurance.providers import ObservationVerdict, ProviderResult

        monitor.seal_observation(
            "test.health.fast", ProviderResult(ObservationVerdict.FAIL, "e" * 64, reason_code="probe_failed"),
            provider_version="fixture-1",
        )
        assert calls == []

        monitor.run_health("test.health.fast")
        assert calls == ["test.health.fast"]
    finally:
        store.close()


def test_precomputed_observation_can_seal_without_reexecuting_provider(tmp_path) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    catalog = _catalog()
    provider = StubProvider("test.provider.fast", error=AssertionError("must not run"))
    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        monitor = AssuranceMonitor(catalog, _registry(provider), ledger)
        result = ProviderResult(
            ObservationVerdict.WARN,
            "f" * 64,
            reason_code="deep_warning",
            observed_at=datetime(2026, 8, 14, tzinfo=UTC),
        )

        snapshot = monitor.seal_observation(
            "test.health.fast",
            result,
            provider_version="deep-2",
        )

        assert provider.calls == 0
        assert snapshot.verdict is ObservationVerdict.WARN
        event = next(
            item for item in ledger.events()
            if item.event_type.value == "observation.recorded"
        )
        assert event.payload["provider_version"] == "deep-2"
        assert ledger.findings()[0]["state"] == "warning"
    finally:
        store.close()


def test_content_free_provider_counts_survive_persistence_and_snapshot_reads(
    tmp_path,
) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    catalog = _catalog()
    provider = StubProvider(
        "test.provider.fast",
        ProviderResult(
            ObservationVerdict.FAIL,
            "e" * 64,
            reason_code="probe_failed",
            counts={"faults": 2, "records": 31},
        ),
    )
    store = _open(tmp_path)
    try:
        monitor = AssuranceMonitor(
            catalog,
            _registry(provider),
            store.assurance_ledger(),
        )

        observed = monitor.run_health("test.health.fast")
        reread = monitor.snapshot("test.health.fast")

        assert dict(observed.counts) == {"faults": 2, "records": 31}
        assert dict(reread.counts) == {"faults": 2, "records": 31}
    finally:
        store.close()


def test_feature_provider_has_no_post_seal_mutation_hook(
    tmp_path,
) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    catalog = _catalog()
    store = _open(tmp_path)
    ledger = store.assurance_ledger()
    hook_events: list[tuple[AssuranceEventType, ...]] = []

    class StatefulProvider(StubProvider):
        def reconcile_observation(self, _result):
            hook_events.append(tuple(event.event_type for event in ledger.events()))

    provider = StatefulProvider("test.provider.fast")
    result = ProviderResult(
        ObservationVerdict.FAIL,
        "d" * 64,
        reason_code="deep_failure",
        observed_at=datetime(2026, 8, 14, tzinfo=UTC),
    )
    try:
        monitor = AssuranceMonitor(catalog, _registry(provider), ledger)

        monitor.seal_observation(
            "test.health.fast",
            result,
            provider_version="deep-1",
        )

        assert hook_events == []
        assert tuple(event.event_type for event in ledger.events()) == (
            AssuranceEventType.OBSERVATION_RECORDED,
            AssuranceEventType.FINDING_OPENED,
        )
    finally:
        store.close()


def test_stale_evidence_warns_only_during_finite_grace_then_fails(tmp_path) -> None:
    from daecore.assurance.contracts import FreshnessPolicy
    from daecore.assurance.monitoring import AssuranceMonitor

    catalog = _catalog(
        fast_cadence=100.0,
        slow_cadence=100.0,
        freshness=FreshnessPolicy(10.0, 5.0, 5.0),
    )
    provider = StubProvider("test.provider.fast", _pass_result())
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        monitor = AssuranceMonitor(catalog, _registry(provider), store.assurance_ledger(), clock=clock)
        monitor.run_health("test.health.fast")
        observed_at = store.assurance_ledger().monitor_states()[0]["observed_at"]

        now[0] += timedelta(seconds=11)
        warning = monitor.reconcile_freshness("test.health.fast")
        assert warning.verdict.value == "warn"
        assert warning.reason_code == "evidence_stale_grace"
        assert store.assurance_ledger().monitor_states()[0]["observed_at"] == observed_at

        now[0] += timedelta(seconds=5)
        failed = monitor.reconcile_freshness("test.health.fast")
        assert failed.verdict.value == "fail"
        assert failed.reason_code == "evidence_stale"
    finally:
        store.close()


def test_resolved_recurrence_opens_a_new_immutable_occurrence(tmp_path) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    catalog = _catalog()
    provider = StubProvider(
        "test.provider.fast",
        ProviderResult(ObservationVerdict.FAIL, "c" * 64, reason_code="probe_failed"),
    )
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        monitor = AssuranceMonitor(catalog, _registry(provider), store.assurance_ledger(), clock=clock)
        monitor.run_health("test.health.fast")
        first = store.assurance_ledger().findings()[0]
        assert json.loads(first["payload"])["reason_code"] == "probe_failed"

        now[0] += timedelta(seconds=1)
        provider.result = _pass_result()
        monitor.run_health("test.health.fast")
        now[0] += timedelta(seconds=1)
        provider.result = replace(provider.result, verdict=ObservationVerdict.FAIL, reason_code="probe_failed")
        monitor.run_health("test.health.fast")

        occurrences = store.assurance_ledger().findings()
        assert len(occurrences) == 2
        assert {item["state"] for item in occurrences} == {"open", "resolved"}
        assert len({item["occurrence_id"] for item in occurrences}) == 2
        assert next(item for item in occurrences if item["occurrence_id"] == first["occurrence_id"])[
            "state"
        ] == "resolved"
    finally:
        store.close()


def test_unchanged_evaluations_compact_into_bounded_heartbeats(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.monitoring import AssuranceMonitor

    catalog = _catalog(fast_cadence=1.0, slow_cadence=1.0)
    provider = StubProvider("test.provider.fast", _pass_result())
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        monitor = AssuranceMonitor(catalog, _registry(provider), store.assurance_ledger(), clock=clock)
        monitor.run_health("test.health.fast")
        now[0] += timedelta(seconds=1)
        monitor.run_health("test.health.fast")
        assert len(store.assurance_ledger().events()) == 1

        now[0] += timedelta(seconds=20)
        monitor.run_health("test.health.fast")
        ledger = store.assurance_ledger()
        assert [item.event_type for item in ledger.events()] == [
            AssuranceEventType.OBSERVATION_RECORDED,
        ]
        assert ledger.heartbeat_journal_size() == 1
        first_evaluated_at = ledger.monitor_states()[0]["evaluated_at"]

        now[0] += timedelta(hours=6)
        monitor.run_health("test.health.fast")

        events = ledger.events()
        assert [item.event_type for item in events] == [
            AssuranceEventType.OBSERVATION_RECORDED,
            AssuranceEventType.OBSERVATION_SEALED,
        ]
        assert events[-1].payload["evaluation_count"] == 2
        assert len(events[-1].payload["evaluations"]) == 1
        assert ledger.heartbeat_journal_size() == 0
        assert ledger.monitor_states()[0]["evaluated_at"] > first_evaluated_at
        ledger.verify_integrity()
        ledger.verify_projection_consistency()
    finally:
        store.close()


def test_growing_measures_leave_an_unchanged_observation_to_heartbeats(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.monitoring import AssuranceMonitor

    catalog = _catalog(fast_cadence=1.0, slow_cadence=1.0)
    provider = StubProvider(
        "test.provider.fast", replace(_pass_result(), measures={"records_checked": 100}),
    )
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        monitor = AssuranceMonitor(catalog, _registry(provider), ledger, clock=clock)
        monitor.run_health("test.health.fast")
        provider.result = replace(provider.result, measures={"records_checked": 180})
        now[0] += timedelta(seconds=20)
        monitor.run_health("test.health.fast")

        assert [event.event_type for event in ledger.events()] == [
            AssuranceEventType.OBSERVATION_RECORDED,
        ]
        assert ledger.heartbeat_journal_size() == 1
        assert "records_checked" not in ledger.monitor_states()[0]["payload"]
    finally:
        store.close()


def test_a_changed_fault_count_is_a_new_observation_with_the_same_verdict(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict, ProviderResult, digest_evidence

    def drift(issues: int) -> ProviderResult:
        counts = {"issues": issues}
        return ProviderResult(
            ObservationVerdict.WARN,
            digest_evidence("test.provider.fast", ObservationVerdict.WARN, "drift", counts),
            reason_code="drift",
            counts=counts,
        )

    catalog = _catalog(fast_cadence=1.0, slow_cadence=1.0)
    provider = StubProvider("test.provider.fast", drift(1))
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        monitor = AssuranceMonitor(catalog, _registry(provider), ledger, clock=clock)
        monitor.run_health("test.health.fast")
        provider.result = drift(2)
        now[0] += timedelta(seconds=20)
        monitor.run_health("test.health.fast")

        observations = [
            event for event in ledger.events()
            if event.event_type is AssuranceEventType.OBSERVATION_RECORDED
        ]
        assert [event.payload["counts"] for event in observations] == [
            {"issues": 1}, {"issues": 2},
        ]
        assert ledger.heartbeat_journal_size() == 0
    finally:
        store.close()


def test_provider_version_change_is_a_durable_observation_not_a_heartbeat(
    tmp_path,
) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.monitoring import AssuranceMonitor

    catalog = _catalog(fast_cadence=1.0, slow_cadence=1.0)
    provider = StubProvider("test.provider.fast", _pass_result())
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        monitor = AssuranceMonitor(catalog, _registry(provider), ledger, clock=clock)
        monitor.run_health("test.health.fast")

        provider.provider_version = "2"
        now[0] += timedelta(seconds=20)
        monitor.run_health("test.health.fast")

        assert [event.event_type for event in ledger.events()] == [
            AssuranceEventType.OBSERVATION_RECORDED,
            AssuranceEventType.OBSERVATION_RECORDED,
        ]
        assert ledger.heartbeat_journal_size() == 0
        assert json.loads(ledger.monitor_states()[0]["payload"])[
            "provider_version"
        ] == "2"
    finally:
        store.close()


def test_heartbeat_row_cap_seals_before_the_journal_can_grow_unbounded(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.assurance import ledger as ledger_module
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.monitoring import AssuranceMonitor

    monkeypatch.setattr(ledger_module, "MAX_HEARTBEAT_JOURNAL_ROWS", 3)
    catalog = _catalog(fast_cadence=1.0, slow_cadence=1.0)
    provider = StubProvider("test.provider.fast", _pass_result())
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        monitor = AssuranceMonitor(catalog, _registry(provider), ledger, clock=clock)
        monitor.run_health("test.health.fast")
        for _ in range(3):
            now[0] += timedelta(seconds=20)
            monitor.run_health("test.health.fast")

        assert ledger.heartbeat_journal_size() == 0
        anchor = ledger.events()[-1]
        assert anchor.event_type is AssuranceEventType.OBSERVATION_SEALED
        assert anchor.payload["evaluation_count"] == 3
    finally:
        store.close()


def test_hot_integrity_detects_tampering_inside_the_bounded_journal(tmp_path) -> None:
    from daecore.assurance.ledger import LedgerIntegrityError
    from daecore.assurance.monitoring import AssuranceMonitor

    catalog = _catalog(fast_cadence=1.0, slow_cadence=1.0)
    provider = StubProvider("test.provider.fast", _pass_result())
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        monitor = AssuranceMonitor(catalog, _registry(provider), ledger, clock=clock)
        monitor.run_health("test.health.fast")
        now[0] += timedelta(seconds=20)
        monitor.run_health("test.health.fast")

        connection = store._connection()
        connection.execute(
            "UPDATE assurance_heartbeat_journal SET payload='{}' WHERE sequence=1"
        )
        connection.commit()

        with pytest.raises(LedgerIntegrityError, match="heartbeat"):
            ledger.verify_hot_integrity()
    finally:
        store.close()


def test_durable_event_trigger_survives_restart_and_clears_only_after_observation(tmp_path) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor

    catalog = _catalog(fast_cadence=1_000.0, slow_cadence=1_000.0)
    provider = StubProvider("test.provider.fast", _pass_result())
    now, clock = _clock()
    store = _open(tmp_path)
    try:
        first = AssuranceMonitor(catalog, _registry(provider), store.assurance_ledger(), clock=clock)
        first.run_health("test.health.fast")
        now[0] += timedelta(seconds=1)
        assert first.record_event("test.fast.changed") == ("test.health.fast",)
        assert store.assurance_ledger().schedule_states()[0]["state"] == "pending"

        restarted = AssuranceMonitor(catalog, _registry(provider), store.assurance_ledger(), clock=clock)
        # The trigger survived; the never-checked slow check still fell due first.
        assert restarted.due_health_ids() == ("test.health.slow", "test.health.fast")
        restarted.run_health("test.health.fast")
        assert store.assurance_ledger().schedule_states()[0]["state"] == "idle"
    finally:
        store.close()


@pytest.mark.parametrize("lock_fault", [False, True], ids=["crash", "lock-fault"])
def test_provider_crash_is_content_free_durable_truth_after_restart(tmp_path, lock_fault) -> None:
    from daecore._exclusive_lock import ExecutionQueueLockError
    from daecore.assurance.monitoring import AssuranceMonitor

    catalog = _catalog()
    # A failed lock keeps its own code, the operator's to repair, rather than reading as a broken check.
    error = ExecutionQueueLockError("native", 13, 5) if lock_fault else RuntimeError("private path C:\\secret")
    crashed = StubProvider("test.provider.fast", error=error)
    store = _open(tmp_path)
    try:
        first = AssuranceMonitor(catalog, _registry(crashed), store.assurance_ledger())
        result = first.run_health("test.health.fast")
        assert result.reason_code == ("execution_queue_lock_failed" if lock_fault else "provider_crashed")

        restarted = AssuranceMonitor(catalog, _registry(), store.assurance_ledger())
        snapshot = restarted.snapshot("test.health.fast")
        assert snapshot.verdict.value == "fail"
        assert snapshot.reason_code == "provider_missing"
        assert "secret" not in str(store.assurance_ledger().events())
    finally:
        store.close()


def test_provider_completion_timestamp_is_not_compared_to_attempt_start(tmp_path) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    catalog = _catalog()
    now, clock = _clock()

    class CompletingProvider:
        provider_id = "test.provider.fast"
        provider_version = "1"

        @staticmethod
        def observe(_health):
            now[0] += timedelta(milliseconds=10)
            return ProviderResult(
                ObservationVerdict.PASS,
                "e" * 64,
                observed_at=now[0],
            )

    store = _open(tmp_path)
    try:
        result = AssuranceMonitor(
            catalog,
            _registry(CompletingProvider()),
            store.assurance_ledger(),
            clock=clock,
        ).run_health("test.health.fast")

        assert result.verdict is ObservationVerdict.PASS
        assert result.observed_at == now[0]
        assert result.evaluated_at == now[0]
    finally:
        store.close()


def test_provider_cannot_extend_freshness_with_future_dated_evidence(tmp_path) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.providers import ObservationVerdict, ProviderResult

    catalog = _catalog()
    now, clock = _clock()
    provider = StubProvider(
        "test.provider.fast",
        ProviderResult(
            ObservationVerdict.PASS,
            "e" * 64,
            observed_at=now[0] + timedelta(seconds=1),
        ),
    )
    store = _open(tmp_path)
    try:
        result = AssuranceMonitor(
            catalog,
            _registry(provider),
            store.assurance_ledger(),
            clock=clock,
        ).run_health("test.health.fast")

        assert result.verdict is ObservationVerdict.FAIL
        assert result.reason_code == "provider_invalid"
    finally:
        store.close()


def test_active_breach_cannot_be_hidden_by_healthy_observation(tmp_path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.monitoring import AssuranceMonitor

    catalog = _catalog()
    store = _open(tmp_path)
    try:
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.BREACH_OPENED,
            {"issue_key": "ledger:global", "state": "open"},
            correlation_id="corr-breach",
        )
        monitor = AssuranceMonitor(
            catalog,
            _registry(StubProvider("test.provider.fast", _pass_result())),
            ledger,
        )

        result = monitor.run_health("test.health.fast")

        assert result.verdict.value == "fail"
        assert result.reason_code == "breach_active"
        assert ledger.findings()[0]["state"] == "open"
    finally:
        store.close()
