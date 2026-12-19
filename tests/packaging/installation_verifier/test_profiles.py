"""Profile, tooling, and first-call contracts for installed verification."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from installation_verifier import (
    classifier_switch,
    daemon_lifecycle,
    daemon_readiness,
    doctor_readback,
    document_reader,
    equivalence,
    host_wiring,
    lifecycle,
    mcp_probe,
    measurements,
    memory_readback,
    payload_identity,
    profiles,
    published_update,
    removal,
    runner,
    sandbox,
    storage_rehearsal,
    tooling,
    update_drills,
    update_exercise,
    update_pipeline,
)
from installation_verifier.receipt import STATUS_FAILED, STATUS_PASSED, Receipt, Step

from daecore.runtime_contracts import runtime_modes
from daecore.status.snapshot import STATUS_SCHEMA_VERSION


@pytest.fixture
def box(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "SANDBOX_BASE", tmp_path / "dt")
    made = sandbox.create()
    yield made
    if made.root.exists():
        sandbox.remove(made)


def _doctor_campaign_payload(*, verdict: str = "pass") -> dict[str, object]:
    from daecore.doctor.contracts import DoctorVerdict
    from tests._helpers.doctor import doctor_result

    return replace(doctor_result(), verdict=DoctorVerdict(verdict)).as_dict()


def test_profiles_are_closed_and_release_alone_requires_a_cold_model_cache() -> None:
    assert profiles.names() == ("quick", "update", "published-update", "release")
    assert profiles.resolve("quick").use_model_blob_cache is True
    assert profiles.resolve("quick").allow_weak_encryption is True
    assert profiles.resolve("update").requires_baseline is True
    assert "baseline_workspace_absorbed" in profiles.resolve("update").scenarios
    assert "baseline_index_ready" in profiles.resolve("update").scenarios
    assert "candidate_doctor_campaign" in profiles.resolve("update").scenarios
    assert profiles.resolve("release").use_model_blob_cache is False
    assert profiles.resolve("release").allow_weak_encryption is False
    # Quick checks first contact and the route sweep. Release measures cold
    # and warm recall against the same query.
    assert profiles.resolve("quick").measurements == ()
    assert "first_mcp_recall" in profiles.resolve("quick").scenarios
    assert "unauthenticated_routes_refused" in profiles.resolve("quick").scenarios
    assert "first_mcp_recall" in profiles.resolve("release").scenarios
    assert "unauthenticated_routes_refused" in profiles.resolve("release").scenarios
    assert "recall_warm" in profiles.resolve("release").measurements
    assert "recall_cold" in profiles.resolve("release").measurements
    with pytest.raises(ValueError, match="unknown installation-verifier profile"):
        profiles.resolve("receipt-label-that-runs-whatever")


def test_each_profile_owes_its_option_dependent_scenarios() -> None:
    quick, update, release = (profiles.resolve(name) for name in (profiles.QUICK, profiles.UPDATE, profiles.RELEASE))
    keychain = ("macos_keychain_isolated", "macos_keychain_roundtrip", "macos_keychain_restored")
    metal = ("daecore_install", "metal_auto_selection", "metal_explicit_selection")
    mapping = ("qualified_relevance_mapping",)
    interrupted = ("candidate_update_interrupted",)

    def required(profile, *, crash_at=None, macos_keychain=False, accelerator="cpu", after_crash=None):
        return profile.required_scenarios(crash_at=crash_at, macos_keychain=macos_keychain, accelerator=accelerator,
                                          after_crash=after_crash)

    assert required(quick) == quick.scenarios
    assert required(quick, macos_keychain=True) == quick.scenarios + keychain
    assert required(update) == update.scenarios + mapping
    assert required(update, crash_at=update_drills.UPDATE_CRASH_BOUNDARIES[0]) == (
        update.scenarios + interrupted + mapping)
    assert required(update, crash_at=update_drills.UPDATE_CRASH_BOUNDARIES[0], after_crash="no-network") == (
        update.scenarios + interrupted + ("update_damaged_after_interruption",) + mapping)
    published = profiles.resolve(profiles.PUBLISHED)
    restarted = required(published, crash_at=update_drills.UPDATE_CRASH_BOUNDARIES[0], after_crash="python-removed")
    assert set(profiles.RELAY_CONTINUITY_SCENARIOS) <= set(published.scenarios)
    assert not set(profiles.RELAY_CONTINUITY_SCENARIOS) & set(restarted)
    assert required(update, accelerator="metal") == update.scenarios + mapping
    assert required(update, crash_at=update_drills.UPDATE_CRASH_BOUNDARIES[0], macos_keychain=True,
                    accelerator="metal") == update.scenarios + interrupted + keychain + mapping
    assert required(release, accelerator="metal") == release.scenarios + metal + mapping
    assert required(release, macos_keychain=True, accelerator="metal") == release.scenarios + keychain + metal + mapping
    assert required(release, accelerator="cuda") == release.scenarios + mapping
    assert release.required_scenarios(crash_at=None, macos_keychain=False, linux_keyring=True, accelerator="cpu") == (
        release.scenarios + ("linux_keyring_roundtrip",) + mapping)
    assert [profile.keeps_daemon_running for profile in (quick, update, release)] == [False, True, False]


@pytest.mark.parametrize(("arguments", "message"), [
    (["--update-crash-at", update_drills.UPDATE_CRASH_BOUNDARIES[0]], "--update-crash-at requires --profile update or published-update"),
    (["--after-crash", "no-network"], "--after-crash requires --update-crash-at and --profile published-update"),
    (["--accelerator", next(mode for mode in runtime_modes() if mode != "cpu")],
     "--accelerator requires --profile update or release for accelerated qualification"),
    (["--baseline-manifest", "baseline.json"],
     "--baseline-manifest is accepted only by --profile update or published-update"),
    (["--baseline-dependency-wheel", "predecessor.whl"],
     "--baseline-dependency-wheel is accepted only by --profile update or published-update"),
])
def test_refusals_name_the_profiles_that_accept_an_option(verify_installation, capsys, arguments, message) -> None:
    with pytest.raises(SystemExit) as caught:
        verify_installation.main(["--profile", "quick", *arguments])
    assert caught.value.code == 2
    assert message in capsys.readouterr().err


def test_every_profile_has_exactly_one_exercise(verify_installation) -> None:
    assert set(verify_installation._EXERCISES) == set(profiles.names())


def test_update_models_stay_publishable_when_the_mapping_check_raises(verify_installation, monkeypatch) -> None:
    """The update exercise proves the models before the relevance mapping check
    runs, so an interrupted check still lets finalization publish them."""
    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(update_exercise, "exercise_update", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(memory_readback, "record_relevance_mapping", interrupted)
    args = SimpleNamespace(
        expected_corpus_additions=None, baseline_manifest=Path("baseline.json"), candidate_source=Path("source"), update_crash_at=None,
        accelerator="metal", dependency_wheel=[], baseline_dependency_wheel=[],
    )
    result = verify_installation._ExerciseResult()

    with pytest.raises(KeyboardInterrupt):
        verify_installation._EXERCISES[profiles.UPDATE](
            None, args, result, manifest=Path("candidate.json"),
            payload={"package": {"version": "1.0"}}, baseline=(Path("w.whl"), Path("s.tar.gz"), {}),
            tooling_root=Path("tooling"),
        )

    assert result.cacheable is True


def test_every_profile_ends_with_the_full_removal() -> None:
    removal = profiles.FULL_REMOVAL_SCENARIOS
    for name in profiles.names():
        tail = profiles.resolve(name).scenarios[-len(removal) - 1:]
        assert tail == (*removal, "no_daemon_left_listening"), name


@pytest.mark.parametrize("profile", profiles.names())
def test_a_failed_exercise_skips_the_removal_and_opens_its_claims(
    verify_installation, monkeypatch, profile,
) -> None:
    """A sandbox kept for diagnosis must still hold the failed installation."""
    monkeypatch.setattr(document_reader, "exercise", lambda _drive: True)
    for module, name in ((lifecycle, "exercise_quick"), (update_exercise, "exercise_update"),
                         (published_update, "exercise_published_update"),
                         (classifier_switch, "exercise_classifier_switch"), (removal, "exercise_removal")):
        monkeypatch.setattr(module, name, lambda *_args, **_kwargs: False)
    monkeypatch.setattr(lifecycle, "exercise_lifecycle", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(measurements, "measure_envelope", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(memory_readback, "record_relevance_mapping", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(removal, "exercise_full_removal",
                        lambda *_args, **_kwargs: pytest.fail("a failed exercise must not be removed"))
    claims = []
    drive = SimpleNamespace(receipt=SimpleNamespace(open_claim=lambda **claim: claims.append(claim)))
    args = SimpleNamespace(
        expected_corpus_additions=None, baseline_manifest=Path("baseline.json"), candidate_source=Path("source"), update_crash_at=None,
        after_crash=None, accelerator="cpu", dependency_wheel=[], baseline_dependency_wheel=[],
    )

    verify_installation._EXERCISES[profile](
        drive, args, verify_installation._ExerciseResult(), manifest=Path("candidate.json"),
        payload={"package": {"version": "1.0"}}, baseline=(Path("w.whl"), Path("s.tar.gz"), {}),
        tooling_root=Path("tooling"), candidate_wheel=Path("c.whl"),
    )

    assert [claim["name"] for claim in claims] == list(profiles.FULL_REMOVAL_SCENARIOS)
    assert {claim["status"] for claim in claims} == {"not_run"}


def test_a_failed_classifier_switch_keeps_the_installation_for_diagnosis(verify_installation, monkeypatch) -> None:
    monkeypatch.setattr(document_reader, "exercise", lambda _drive: True)
    monkeypatch.setattr(lifecycle, "exercise_lifecycle", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(measurements, "measure_envelope", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(memory_readback, "record_relevance_mapping", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(classifier_switch, "exercise_classifier_switch", lambda *_args, **_kwargs: False)
    for name in ("exercise_removal", "exercise_full_removal"):
        monkeypatch.setattr(removal, name, lambda *_args, **_kwargs: pytest.fail("a failed switch must stay"))
    claims = []
    drive = SimpleNamespace(receipt=SimpleNamespace(open_claim=lambda **claim: claims.append(claim)))
    args = SimpleNamespace(accelerator="cpu")
    verify_installation._EXERCISES[profiles.RELEASE](
        drive, args, verify_installation._ExerciseResult(), tooling_root=Path("tooling"), candidate_wheel=Path("c.whl"),
    )
    assert [claim["name"] for claim in claims] == list(profiles.FULL_REMOVAL_SCENARIOS)


@pytest.mark.parametrize("profile", [profiles.QUICK, profiles.UPDATE])
def test_cached_profiles_publish_the_models_kept_before_purge(verify_installation, tmp_path, monkeypatch, profile):
    monkeypatch.setattr(document_reader, "exercise", lambda _drive: True)
    box = SimpleNamespace(root=tmp_path / "box", models_home=tmp_path / "box" / "home" / "models")
    content = b"model bytes"
    digest = hashlib.sha256(content).hexdigest()
    blob = box.models_home / "blobs" / "sha256" / digest[:2] / digest
    blob.parent.mkdir(parents=True)
    blob.write_bytes(content)
    monkeypatch.setattr(lifecycle, "exercise_quick", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(update_exercise, "exercise_update", lambda *_args, **_kwargs: True)
    mapped = []
    monkeypatch.setattr(memory_readback, "record_relevance_mapping",
                        lambda _drive, **kwargs: mapped.append(kwargs) or True)
    removed = []

    def purge(drive, *, installer_python):
        removed.append(installer_python)
        shutil.rmtree(drive.box.root / "home")

    @contextlib.contextmanager
    def installer(*_args):
        yield SimpleNamespace(python=Path("installer-python"))

    monkeypatch.setattr(removal, "exercise_full_removal", purge)
    monkeypatch.setattr(verify_installation.tooling, "ensure_installer", installer)
    args = SimpleNamespace(
        expected_corpus_additions=None, baseline_manifest=Path("baseline.json"), candidate_source=Path("source"), update_crash_at=None,
        accelerator="cpu", dependency_wheel=[], baseline_dependency_wheel=[], installer="pipx", pipx_python=None,
    )
    result = verify_installation._ExerciseResult()

    verify_installation._EXERCISES[profile](
        SimpleNamespace(box=box), args, result, manifest=Path("candidate.json"),
        payload={"package": {"version": "1.0"}}, baseline=(Path("w.whl"), Path("s.tar.gz"), {}),
        tooling_root=tmp_path / "tooling",
    )

    assert mapped == ([{"mode": "cpu", "token": "promotaris"}] if profile == profiles.UPDATE else [])
    assert removed == [Path("installer-python")]
    assert not box.models_home.exists()
    assert result.cacheable is True
    assert result.model_blobs is not None and not result.model_blobs.is_relative_to(box.root / "home")
    kept = result.model_blobs / blob.relative_to(box.models_home)
    assert kept.read_bytes() == content
    published = tooling.publish_model_blobs(tooling.ensure_root(tmp_path / "tooling"), result.model_blobs)
    assert (published.files, published.bytes) == (1, len(content))


def test_update_doctor_campaign_rejects_a_complete_but_failed_campaign() -> None:
    class Drive:
        def run(self, *_args, **_kwargs):
            return runner.Outcome(
                command=("daecore", "doctor", "--json"),
                returncode=1,
                stdout=json.dumps(_doctor_campaign_payload(verdict="failed")),
                stderr="",
                duration_ms=1.0,
                accept=(0, 1),
            )

    _outcome, healthy, evidence = doctor_readback.doctor_campaign_readback(
        Drive(), require_no_failures=True,
    )

    assert healthy is False
    assert evidence["verdict"] == "failed"


def test_quick_requires_working_models_even_if_doctor_completed():
    payload = _doctor_campaign_payload(verdict="failed")
    check = next(row for area in payload["areas"] for row in area["checks"]
                 if row["id"] == "models.inference.health")
    check.update(verdict="failed", reason_code="required_model_missing")
    provider = next(row for row in payload["scan"]["providers"] if row["health_id"] == check["id"])
    provider.update(verdict="fail", reason_code=check["reason_code"])
    outcome = runner.Outcome(command=("daecore", "doctor", "--json"), returncode=1, stdout=json.dumps(payload),
                             stderr="", duration_ms=1.0, accept=(0, 1))
    drive = SimpleNamespace(run=lambda *_args, **_kwargs: outcome)

    assert doctor_readback.doctor_campaign_readback(drive)[1]
    _, passed, evidence = doctor_readback.doctor_campaign_readback(drive, require_model_inference=True)
    assert not passed
    assert evidence["model_inference_verdict"] == "failed"


def test_quick_requires_the_provider_evidence_for_a_passing_model_check():
    payload = _doctor_campaign_payload()
    providers = payload["scan"]["providers"]
    providers[:] = [row for row in providers if row["health_id"] != "models.inference.health"]
    outcome = runner.Outcome(command=("daecore", "doctor", "--json"), returncode=0, stdout=json.dumps(payload),
                             stderr="", duration_ms=1.0, accept=(0, 1))
    drive = SimpleNamespace(run=lambda *_args, **_kwargs: outcome)
    _, passed, evidence = doctor_readback.doctor_campaign_readback(drive, require_model_inference=True)
    assert not passed
    assert evidence["model_inference_verdict"] == "pass"
    assert not evidence["model_inference_observed"]


def _status(failed: dict) -> runner.Outcome:
    return runner.Outcome(
        command=("daecore", "status", "--json"),
        returncode=0,
        stdout=json.dumps({"background_tasks": {"failed_tasks": failed}}),
        stderr="",
        duration_ms=1.0,
    )


def test_doctor_waits_for_a_planned_retry_to_run(monkeypatch) -> None:
    replies = [_status({"name_observation": {}}), _status({})]

    class Drive:
        def run(self, *_args, **_kwargs):
            return replies.pop(0)

    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    doctor_readback.await_planned_retries(Drive())

    assert replies == []


def test_doctor_stops_waiting_for_a_task_that_keeps_failing() -> None:
    """The wait is bounded and changes no verdict: Doctor then reports the failure itself."""
    class Drive:
        def run(self, *_args, **_kwargs):
            return _status({"name_observation": {}})

    doctor_readback.await_planned_retries(Drive(), seconds=0)


def test_update_doctor_campaign_rejects_an_empty_complete_campaign() -> None:
    payload = _doctor_campaign_payload()
    payload["scan"]["providers"] = []

    class Drive:
        def run(self, *_args, **_kwargs):
            return runner.Outcome(
                command=("daecore", "doctor", "--json"),
                returncode=0,
                stdout=json.dumps(payload),
                stderr="",
                duration_ms=1.0,
            )

    _outcome, healthy, evidence = doctor_readback.doctor_campaign_readback(
        Drive(), require_no_failures=True,
    )

    assert healthy is False
    assert evidence["provider_count"] == 0


@pytest.mark.parametrize('version', ['previous', 'future', 'noninteger'])
def test_doctor_requires_the_current_production_schema(version):
    payload = _doctor_campaign_payload()
    assert doctor_readback._doctor_checks(payload) is not None
    current = payload['schema_version']
    payload['schema_version'] = {'previous': current - 1, 'future': current + 1,
                                 'noninteger': float(current)}[version]
    assert doctor_readback._doctor_checks(payload) is None


def test_update_doctor_campaign_accepts_complete_attention_evidence() -> None:
    payload = _doctor_campaign_payload(verdict="attention")
    area = next(area for area in payload['areas'] if any(
        check['id'] == 'models.acceleration.health' for check in area['checks']
    ))
    area['verdict'] = 'attention'
    check = next(check for check in area['checks'] if check['id'] == 'models.acceleration.health')
    check.update({
        "verdict": "attention",
        "reason_code": "acceleration_not_active",
    })
    provider = next(row for row in payload['scan']['providers'] if row['health_id'] == 'models.acceleration.health')
    provider.update({
        "verdict": "warn",
        "reason_code": "acceleration_not_active",
    })

    class Drive:
        def run(self, *_args, **_kwargs):
            return runner.Outcome(
                command=("daecore", "doctor", "--json"),
                returncode=0,
                stdout=json.dumps(payload),
                stderr="",
                duration_ms=1.0,
            )

    _outcome, complete, evidence = doctor_readback.doctor_campaign_readback(
        Drive(), require_no_failures=True,
    )

    assert complete is True
    assert evidence["attention_checks"] == ["models.acceleration.health"]


def test_update_doctor_campaign_rejects_unapproved_attention() -> None:
    payload = _doctor_campaign_payload(verdict="attention")
    payload["areas"][0]["verdict"] = "attention"
    payload["areas"][0]["checks"][0].update({
        "verdict": "attention",
        "reason_code": "model_evidence_aging",
    })
    payload["scan"]["providers"][0].update({
        "verdict": "warn",
        "reason_code": "model_evidence_aging",
    })

    class Drive:
        def run(self, *_args, **_kwargs):
            return runner.Outcome(
                command=("daecore", "doctor", "--json"),
                returncode=0,
                stdout=json.dumps(payload),
                stderr="",
                duration_ms=1.0,
            )

    _outcome, complete, _evidence = doctor_readback.doctor_campaign_readback(
        Drive(), require_no_failures=True,
    )

    assert complete is False






def test_daemon_readiness_polls_status_until_recall_is_ready(monkeypatch) -> None:
    calls = []

    class Drive:
        def run(self, *args, **_kwargs):
            calls.append(args)
            ready = len(calls) > 1
            return runner.Outcome(
                command=("daecore", *args),
                returncode=0,
                stdout=json.dumps({
                    "daemon": {
                        "state": "running",
                        "recall_ready": ready,
                        "runtime_fingerprint": "a" * 32,
                        "attachments": {"keep_running": True},
                    },
                }),
                stderr="",
                duration_ms=1.0,
            )

    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    _outcome, ready, evidence = daemon_readiness.wait_for_daemon_readiness(
        Drive(),
        require_resident=True,
        timeout=1.0,
    )

    assert ready is True
    assert calls == [("status", "--json"), ("status", "--json")]
    assert evidence["recall_ready"] is True


def _settling_drive(home: Path):
    status = json.dumps({"daemon": {
        "state": "running", "recall_ready": True, "runtime_fingerprint": "a" * 32,
        "attachments": {"keep_running": True}, "started_at": "2026-10-27T16:09:19-05:00",
    }})

    class Drive:
        box = SimpleNamespace(home=home)

        def run(self, *args, **_kwargs):
            return runner.Outcome(command=("daecore", *args), returncode=0, stdout=status, stderr="", duration_ms=1.0)

    return Drive()


def _scheduler_pass(timestamp: str) -> str:
    return json.dumps({"timestamp": timestamp, "kind": "operation.completed",
                       "operation_type": "daecore.background.daemon_scheduler"})


def test_restart_waits_for_the_predecessor_to_finish_its_startup_pass(monkeypatch, tmp_path) -> None:
    events = tmp_path / "daemon_events.jsonl"
    polls = []

    def sleep(_seconds):
        polls.append(1)
        if len(polls) == 2:
            # A pass logged before this daemon started does not count.
            events.write_text("\n".join([_scheduler_pass("2026-10-27T21:09:10+00:00"),
                                         _scheduler_pass("2026-10-27T21:09:28+00:00")]), encoding="utf-8")

    monkeypatch.setattr(time, "sleep", sleep)

    evidence = daemon_readiness.wait_for_startup_maintenance(_settling_drive(tmp_path), timeout=30.0)

    assert evidence["ready"] is True and evidence["startup_pass_completed"] is True
    assert len(polls) == 2


def test_a_daemon_with_no_startup_pass_is_waited_for_only_until_the_bound(monkeypatch, tmp_path) -> None:
    (tmp_path / "daemon_events.jsonl").write_text(_scheduler_pass("2026-10-27T21:09:10+00:00"), encoding="utf-8")
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    evidence = daemon_readiness.wait_for_startup_maintenance(_settling_drive(tmp_path), timeout=0.05)

    assert evidence["ready"] is True and evidence["startup_pass_completed"] is False


def test_readiness_and_the_startup_pass_share_one_bound(monkeypatch, tmp_path) -> None:
    now = [0.0]

    def spend(seconds):
        now[0] += seconds

    monkeypatch.setattr(daemon_readiness, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=spend))
    drive = _settling_drive(tmp_path)
    status = drive.run

    def slow_status(*args, **kwargs):
        spend(30.0)  # a status read slowed by a busy host
        return status(*args, **kwargs)

    drive.run = slow_status

    evidence = daemon_readiness.wait_for_startup_maintenance(drive, timeout=60.0)

    assert evidence["ready"] is True and evidence["startup_pass_completed"] is False
    # The last poll pause may end just past the bound.
    assert evidence["waited_ms"] <= 60_500


def test_mcp_failure_preserves_a_started_but_incomplete_first_call() -> None:
    progress = mcp_probe._initial_result('recall')
    progress['initialized'] = True
    progress['first_call_started'] = 1

    failed = mcp_probe._failed_result(progress, TimeoutError('cold call'))

    assert failed['initialized'] is True
    assert failed['first_call_started'] == 1
    assert failed['first_call_completed'] == 0
    assert failed['error_type'] == 'TimeoutError'
    # The lane's requested first call is named from the start, so a probe
    # that dies in session setup still reports the call it was asked for.
    assert failed['first_call'] == 'recall'


def _served(packet):
    from daecore.server.packets import PendingToolResult

    return PendingToolResult(packet).serialize(time.perf_counter())


@pytest.mark.parametrize(('items', 'expected'), [([], True), ([{'id': 'mem_0123', 'content': 'x'}], True)])
def test_the_probe_accepts_what_a_served_read_tool_serializes(items, expected):
    from daecore.server.packets import envelope

    for tool in ('recent_context', 'recall'):
        result = _served({**envelope(tool, outcome='served', duration_ms=1.0), 'items': items, 'count': len(items)})
        assert mcp_probe._ok(result, tool=tool) is expected
    healthy = _served({**envelope('health', outcome='healthy', duration_ms=1.0), 'readiness': {}})
    assert mcp_probe._ok(healthy, tool='health')


@pytest.mark.parametrize('packet', [
    {'duration_ms': 1.0, 'outcome': 'error', 'code': 'activity_unavailable', 'error': 'unreadable'},
    {'duration_ms': 1.0, 'outcome': 'served', 'items': 'not a list'},
    {'duration_ms': 1.0, 'items': []},
    None,
], ids=['failure-body', 'items-not-a-list', 'no-outcome', 'not-an-object'])
def test_recent_context_probe_checks_the_tool_result_not_just_mcp_delivery(packet):
    from mcp.types import CallToolResult

    result = CallToolResult.model_validate({
        'isError': False,
        'content': [{'type': 'text', 'text': json.dumps(packet)}],
    })
    assert not mcp_probe._ok(result, tool='recent_context')


def test_the_probe_rejects_a_reply_marked_as_an_error():
    from daecore.server.packets import envelope

    result = _served({**envelope('recent_context', outcome='served', duration_ms=1.0), 'items': [], 'count': 0})
    assert mcp_probe._ok(result, tool='recent_context')
    result.is_error = True
    assert not mcp_probe._ok(result, tool='recent_context')


def test_recall_probe_rejects_a_tool_error_delivered_as_text():
    from mcp.types import CallToolResult

    result = CallToolResult.model_validate({
        'isError': False, 'content': [{'type': 'text', 'text': 'ERROR: retrieval_changed'}],
    })
    assert not mcp_probe._ok(result, tool='recall')


def test_update_profile_requires_an_explicit_baseline(verify_installation, capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        verify_installation.main(["--profile", "update"])
    assert caught.value.code == 2
    assert "--profile update requires --baseline-manifest" in capsys.readouterr().err


def test_only_the_baseline_manifest_is_bound_by_custody_alone(verify_installation, tmp_path, monkeypatch) -> None:
    candidate, predecessor = tmp_path / 'candidate.json', tmp_path / 'baseline.json'
    candidate.write_text('{}', encoding='utf-8')
    predecessor.write_text('{}', encoding='utf-8')
    resolved = []

    def resolve(path, *, baseline=False):
        resolved.append((path.name, baseline))
        if len(resolved) == 2:
            raise SystemExit('both manifests resolved')
        return tmp_path / 'candidate.whl', tmp_path / 'candidate.tar.gz', {}

    monkeypatch.setattr(verify_installation, '_resolve_artifacts', resolve)
    with pytest.raises(SystemExit, match='both manifests resolved'):
        verify_installation.main([
            '--profile', 'update', '--manifest', str(candidate), '--baseline-manifest', str(predecessor),
        ])
    assert resolved == [('candidate.json', False), ('baseline.json', True)]


def test_predecessor_wheel_requires_an_explicit_candidate_wheel(verify_installation, capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        verify_installation.main([
            '--profile', 'update', '--baseline-manifest', 'predecessor.json',
            '--baseline-dependency-wheel', 'predecessor.whl',
        ])
    assert caught.value.code == 2
    assert 'requires --dependency-wheel for the candidate' in capsys.readouterr().err


def test_non_update_profile_refuses_a_baseline_manifest(
    verify_installation,
    tmp_path,
) -> None:
    manifest = tmp_path / "baseline.json"
    manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as caught:
        verify_installation.main([
            "--profile", "quick", "--baseline-manifest", str(manifest),
        ])
    assert caught.value.code == 2


@pytest.mark.parametrize('boundary', ['install', 'test-launch', 'preloaded-test-support'])
def test_unexpected_harness_abort_retains_state_and_seals_the_receipt(
    box,
    tmp_path,
    monkeypatch,
    verify_installation,
    boundary,
) -> None:
    manifest = tmp_path / 'release-custody.json'
    manifest.write_text('{}', encoding='utf-8')
    wheel = tmp_path / 'candidate.whl'
    sdist = tmp_path / 'candidate.tar.gz'
    wheel.touch()
    sdist.touch()
    receipt_path = tmp_path / 'installation-verification.json'
    monkeypatch.setattr(
        verify_installation,
        '_resolve_artifacts',
        lambda _path: (wheel, sdist, {}),
    )
    monkeypatch.setattr(
        verify_installation,
        '_artifact_digests',
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(
        verify_installation.sandbox,
        'create',
        lambda **_kwargs: box,
    )
    monkeypatch.setattr(
        verify_installation.tooling,
        'ensure_pipx',
        lambda *_args, **_kwargs: contextlib.nullcontext(tooling.InstallerRuntime(
            python=tmp_path / 'pipx-python',
            version=tooling.PIPX_VERSION,
            python_version='3.12',
            managed=True,
        )),
    )
    monkeypatch.setattr(
        runner.Runner,
        'install_exact_wheel',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError('unexpected harness boundary')
        ),
    )

    from daecore.testing import launch

    reason = 'unexpected harness boundary'
    if boundary == 'test-launch':
        monkeypatch.setattr(launch, 'activate', lambda *_a: (_ for _ in ()).throw(RuntimeError(reason)))
    elif boundary == 'preloaded-test-support':
        monkeypatch.setattr(launch, '__file__', str(tmp_path / 'another-source/testing/launch.py'))
        reason = 'test support was imported from a different source tree'

    with pytest.raises(RuntimeError, match=reason):
        verify_installation.main([
            '--manifest', str(manifest),
            '--tooling-root', str(tmp_path / 'tooling'),
            '--receipt', str(receipt_path),
        ])

    sentinel = json.loads(
        (box.root / sandbox.SENTINEL_NAME).read_text(encoding='utf-8')
    )
    payload = json.loads(receipt_path.read_text(encoding='utf-8'))
    assert sentinel['retained'] is True
    assert payload['finished_at'] is not None
    assert payload['verdict'] == STATUS_FAILED


def test_receipt_names_the_exact_profile_scenario_contract(tmp_path) -> None:
    expected = profiles.resolve("quick").scenarios
    book = Receipt(
        path=tmp_path / "receipt.json",
        profile="quick",
        required_scenarios=expected,
        run_id="run-1",
        started_at="2026-08-27T00:00:00Z",
        roles={},
    )
    assert book.payload["required_scenarios"] == list(expected)


def test_release_measurement_contract_matches_every_implemented_driver(
    verify_installation,
) -> None:
    driven = (
        *measurements.BASELINE_MEASUREMENTS,
        *measurements.INDEX_DERIVED_MEASUREMENTS,
        *daemon_lifecycle.DAEMON_MEASUREMENTS,
        *daemon_lifecycle.COLD_START_MEASUREMENTS,
    )

    assert profiles.resolve("release").measurements == driven


def test_release_contract_can_seal_a_clean_receipt(tmp_path) -> None:
    profile = profiles.resolve("release")
    book = Receipt(
        path=tmp_path / "release.json",
        profile="release",
        required_scenarios=profile.scenarios,
        run_id="release-clean",
        started_at="2026-08-27T00:00:00Z",
        roles={},
    )
    for name in profile.scenarios:
        book.step(Step(name=name, status=STATUS_PASSED))
    for name in profile.measurements:
        book.measure(
            name=name,
            unit="ms",
            samples=[1.0],
            threshold=None,
            threshold_source="unjudged test distribution",
            cost_class="test",
        )

    assert book.finish(finished_at="2026-08-27T00:01:00Z") == STATUS_PASSED
    assert book.payload["scenario_coverage"]["complete"] is True
    book.close()


def test_missing_required_scenario_prevents_a_passing_receipt(tmp_path) -> None:
    book = Receipt(
        path=tmp_path / "receipt.json",
        profile="quick",
        required_scenarios=("install_exact_wheel:candidate", "first_mcp_recall"),
        run_id="run-2",
        started_at="2026-08-27T00:00:00Z",
        roles={},
    )
    book.step(Step(name="install_exact_wheel:candidate", status=STATUS_PASSED))

    assert book.finish(finished_at="2026-08-27T00:01:00Z") == "degraded"
    assert book.payload["scenario_coverage"]["missing"] == ["first_mcp_recall"]


def test_tooling_root_refuses_an_unowned_existing_directory(tmp_path) -> None:
    root = tmp_path / "foreign"
    # Private, so the missing sentinel (not the POSIX mode) is what refuses it.
    root.mkdir(mode=0o700)
    (root / "operator.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(tooling.ToolingError, match="without its sentinel"):
        tooling.ensure_root(root)

    assert (root / "operator.txt").read_text(encoding="utf-8") == "keep"


def test_tooling_root_is_idempotent_and_canonical(tmp_path) -> None:
    root = tooling.ensure_root(tmp_path / "owned")
    assert tooling.ensure_root(root) == root
    payload = json.loads((root / tooling.SENTINEL_NAME).read_text(encoding="utf-8"))
    assert payload["schema"] == tooling.SENTINEL_SCHEMA
    assert Path(payload["canonical_path"]) == root.resolve()


def test_unique_default_receipt_needs_no_lock_file(tmp_path) -> None:
    path = tmp_path / "installation-verification-run.json"
    book = Receipt(
        path=path,
        profile="quick",
        run_id="unique-run",
        started_at="2026-08-27T00:00:00Z",
        roles={},
        path_is_unique=True,
    )

    assert path.is_file()
    assert not path.with_name(path.name + ".lock").exists()
    book.close()


def test_explicit_receipt_lock_lives_under_verifier_tooling(tmp_path) -> None:
    root = tooling.ensure_root(tmp_path / "tooling")
    path = tmp_path / "dist" / "installation-verification.json"
    lock = tooling.receipt_lock_path(root, path)
    book = Receipt(
        path=path,
        profile="quick",
        run_id="explicit-run",
        started_at="2026-08-27T00:00:00Z",
        roles={},
        lock_path=lock,
    )

    assert lock.is_file()
    assert lock.is_relative_to(root)
    assert not path.with_name(path.name + ".lock").exists()
    book.close()


def test_local_failure_diagnostics_keep_only_the_newest_twenty(tmp_path) -> None:
    root = tooling.ensure_root(tmp_path / "tooling")
    diagnostics = root / "diagnostics"
    diagnostics.mkdir()
    for index in range(25):
        path = diagnostics / f"{index:012x}.transcript.txt"
        path.write_text(str(index), encoding="utf-8")
        stamp = 1_800_000_000_000_000_000 + index * 1_000_000_000
        os.utime(path, ns=(stamp, stamp))

    current = tooling.diagnostic_path(root, "abcdef123456")
    current.write_text("current", encoding="utf-8")

    assert len(list(diagnostics.glob("*.transcript.txt"))) == 20
    assert current.is_file()


def test_explicit_pipx_interpreter_is_validated(tmp_path, monkeypatch) -> None:
    python = tmp_path / "python.exe"
    python.touch()
    seen = []
    monkeypatch.setattr(
        tooling,
        "_pipx_version",
        lambda selected: seen.append(selected) or "9.8.7",
    )
    monkeypatch.setattr(tooling, "_python_version", lambda _selected: "3.12")

    with tooling.ensure_pipx(tmp_path / "unused", python) as result:

        assert result.python == python.resolve()
        assert result.version == "9.8.7"
        assert result.python_version == "3.12"
        assert result.managed is False
        assert seen == [python.resolve()]


def test_managed_pipx_rebuilds_an_incomplete_owned_target(
    tmp_path,
    monkeypatch,
) -> None:
    root = tooling.ensure_root(tmp_path / "tooling")
    expected_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    target = root / "pipx" / f"python-{expected_python}" / tooling.PIPX_VERSION
    target.mkdir(parents=True)
    (target / "incomplete.txt").write_text("broken", encoding="utf-8")

    def create(_builder, staged):
        python = tooling._python_in(Path(staged))
        python.parent.mkdir(parents=True)
        python.touch()

    monkeypatch.setattr(tooling.venv.EnvBuilder, "create", create)
    install_call = {}

    def install(*_args, **kwargs):
        install_call.update(kwargs)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(tooling.subprocess, "run", install)
    monkeypatch.setattr(tooling, "_pipx_version", lambda _python: tooling.PIPX_VERSION)
    monkeypatch.setattr(tooling, "_python_version", lambda _python: expected_python)

    with tooling.ensure_pipx(root) as result:

        assert result.python == tooling._python_in(target)
        assert result.managed is True
        assert not (target / "incomplete.txt").exists()
        assert install_call["env"]["PIP_NO_CACHE_DIR"] == "1"
        assert "PIP_CACHE_DIR" not in install_call["env"]
        assert Path(install_call["cwd"]).name.endswith(".staged")


def test_managed_pipx_reaps_a_killed_provisioner_staging_tree(
    tmp_path,
    monkeypatch,
) -> None:
    root = tooling.ensure_root(tmp_path / "tooling")
    expected_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    parent = root / "pipx" / f"python-{expected_python}"
    target = parent / tooling.PIPX_VERSION
    python = tooling._python_in(target)
    python.parent.mkdir(parents=True)
    python.touch()
    orphan = parent / f".{tooling.PIPX_VERSION}-deadbeef.staged"
    orphan.mkdir()
    (orphan / "partial.txt").write_text("partial", encoding="utf-8")
    monkeypatch.setattr(tooling, "_pipx_version", lambda _python: tooling.PIPX_VERSION)
    monkeypatch.setattr(tooling, "_python_version", lambda _python: expected_python)

    with tooling.ensure_pipx(root) as result:

        assert result.python == python
        assert not orphan.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX umask; Windows custody is governed by ACLs")
def test_managed_pipx_provisions_under_a_group_writable_umask(tmp_path, monkeypatch) -> None:
    """A 002 umask must not make the verifier refuse directories it just created itself."""
    expected_python = f"{sys.version_info.major}.{sys.version_info.minor}"

    def create(_builder, staged):
        python = tooling._python_in(Path(staged))
        python.parent.mkdir(parents=True)
        python.touch()

    monkeypatch.setattr(tooling.venv.EnvBuilder, "create", create)
    monkeypatch.setattr(tooling.subprocess, "run",
                        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(tooling, "_pipx_version", lambda _python: tooling.PIPX_VERSION)
    monkeypatch.setattr(tooling, "_python_version", lambda _python: expected_python)
    previous = os.umask(0o002)
    try:
        root = tooling.ensure_root(tmp_path / "tooling")
        with tooling.ensure_pipx(root) as result:
            assert result.managed is True
    finally:
        os.umask(previous)


def test_package_cache_is_disposable_with_each_run(box) -> None:
    env = sandbox.child_env(box)

    assert Path(env["PIP_CACHE_DIR"]).is_relative_to(box.root)
    assert Path(env["UV_CACHE_DIR"]).is_relative_to(box.root)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows inbox PowerShell")
def test_windows_job_broker_shell_is_on_the_curated_path(box) -> None:
    env = sandbox.child_env(box)
    resolved = shutil.which("powershell.exe", path=env["PATH"])

    assert resolved is not None
    assert Path(resolved).is_relative_to(Path(os.environ["SystemRoot"]))


def test_model_blob_cache_round_trips_only_content_addressed_files(tmp_path) -> None:
    root = tooling.ensure_root(tmp_path / "tooling")
    first_models = tmp_path / "first-models"
    content = b"verified-model-bytes"
    digest = hashlib.sha256(content).hexdigest()
    source = first_models / "blobs" / "sha256" / digest[:2] / digest
    source.parent.mkdir(parents=True)
    source.write_bytes(content)
    (source.parent / "ignore.tmp").write_text("not a blob", encoding="utf-8")

    published = tooling.publish_model_blobs(root, first_models)
    second_models = tmp_path / "second-models"
    seeded = tooling.seed_model_blobs(root, second_models)
    target = second_models / "blobs" / "sha256" / digest[:2] / digest

    assert published.files == seeded.files == 1
    assert published.bytes == seeded.bytes == len(content)
    assert target.read_bytes() == content
    assert not (
        root / "model-blobs" / "sha256" / digest[:2] / "ignore.tmp"
    ).exists()


def test_model_blob_cache_rejects_filename_only_content_claims(tmp_path) -> None:
    root = tooling.ensure_root(tmp_path / "tooling")
    models = tmp_path / "models"
    digest = "a" * 64
    source = models / "blobs" / "sha256" / "aa" / digest
    source.parent.mkdir(parents=True)
    source.write_bytes(b"not-the-named-digest")

    published = tooling.publish_model_blobs(root, models)

    assert published.files == 0
    assert published.rejected == 1
    assert not (root / "model-blobs" / "sha256" / "aa" / digest).exists()


def test_model_blob_cache_prunes_oldest_bytes_to_its_fixed_ceiling(tmp_path) -> None:
    cache = tmp_path / "sha256"
    old_content = b"old-model"
    new_content = b"new-model"
    paths = []
    for index, content in enumerate((old_content, new_content)):
        digest = hashlib.sha256(content).hexdigest()
        path = cache / digest[:2] / digest
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
        stamp = 1_800_000_000_000_000_000 + index * 1_000_000_000
        os.utime(path, ns=(stamp, stamp))
        paths.append(path)

    removed = tooling._prune_model_blobs_locked(
        cache, max_bytes=len(new_content),
    )

    assert removed == (1, len(old_content))
    assert not paths[0].exists()
    assert paths[1].read_bytes() == new_content


def test_managed_runtime_probe_returns_only_a_real_candidate_python(
    tmp_path,
    box,
    monkeypatch,
) -> None:
    active = tmp_path / "runtime" / "daecore-0.2.0"
    python = active / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    drive = runner.Runner(
        box,
        Receipt(
            path=tmp_path / "receipt.json",
            profile="update",
            run_id="run-active",
            started_at="2026-08-27T00:00:00Z",
            roles=box.roles(),
        ),
    )
    monkeypatch.setattr(
        drive,
        "_launch",
        lambda *_args, **_kwargs: runner.Outcome(
            command=("python", "-c"),
            returncode=0,
            stdout=json.dumps({"target": str(active)}),
            stderr="",
            duration_ms=1.0,
        ),
    )

    assert drive.active_runtime_python() == python


def test_the_sandbox_copy_of_the_probe_imports_its_transport(tmp_path, box, monkeypatch) -> None:
    drive = runner.Runner(
        box,
        Receipt(
            path=tmp_path / "receipt.json", profile="release", run_id="run-probe",
            started_at="2026-09-03T00:00:00Z", roles=box.roles(),
        ),
    )
    launched = []

    def capture(command, **_kwargs):
        launched.append(command)
        return runner.Outcome(command=tuple(command), returncode=0, stdout="{}", stderr="", duration_ms=1.0)

    monkeypatch.setattr(drive, "_launch", capture)
    monkeypatch.setattr(drive, "active_runtime_python", lambda: None)
    drive.probe_mcp()
    staged = Path(launched[0][1])
    assert staged.is_relative_to(box.root)
    # Run the copy as the runner does, without the repository on any path.
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, str(staged), "--help"],
        cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )
    assert done.returncode == 0, done.stderr


def test_the_probe_deadline_follows_the_first_call_it_measures(
    tmp_path,
    box,
    monkeypatch,
) -> None:
    """A cold recall absorbs daemon spawn and embedder residency, so it gets
    the daemon-backed CLI allowance; the history read stays short. The child
    owns the measured deadline and the subprocess cap only outlives it."""
    drive = runner.Runner(
        box,
        Receipt(
            path=tmp_path / "receipt.json",
            profile="release",
            run_id="run-probe",
            started_at="2026-09-03T00:00:00Z",
            roles=box.roles(),
        ),
    )
    launched: list[tuple[tuple[str, ...], float]] = []
    environments = []

    def capture(command, *, timeout, cwd, environment=None):
        launched.append((tuple(command), timeout))
        environments.append(environment)
        return runner.Outcome(
            command=tuple(command), returncode=0, stdout="{}", stderr="", duration_ms=1.0,
        )

    monkeypatch.setattr(drive, "_launch", capture)
    monkeypatch.setattr(drive, "active_runtime_python", lambda: None)

    drive.probe_mcp(first_call="recall", query="seeded")
    drive.probe_mcp()
    # A recovering update may hold the first answer much longer; the relay
    # is given the same wait through its own setting, over the host's.
    drive.probe_mcp(
        first_call="health", timeout=1500.0, spawn_timeout=1500,
        server=("python.exe", "relay.py"), server_env={"A": "1", "DAECORE_SPAWN_TIMEOUT": "60"},
    )
    # The daemon's restart path parses the variable as an integer.
    with pytest.raises(TypeError):
        drive.probe_mcp(first_call="health", spawn_timeout=1500.0)

    (recall_command, recall_cap), (history_command, history_cap), (health_command, health_cap) = launched
    assert health_command[health_command.index("--first-call") + 1] == "health"
    assert health_command[health_command.index("--timeout") + 1] == "1500.0"
    # The host's command, not the launcher: its executable, then each argument.
    assert health_command[health_command.index("--server") + 1] == "python.exe"
    assert "--server-arg=relay.py" in health_command
    assert not any(part.startswith("--server-arg") for part in recall_command)
    assert health_cap == 1560.0
    assert environments == [None, None, {"A": "1", "DAECORE_SPAWN_TIMEOUT": "1500"}]
    assert recall_command[recall_command.index("--timeout") + 1] == str(
        runner.COLD_RECALL_PROBE_TIMEOUT_SEC
    )
    assert recall_cap == runner.COLD_RECALL_PROBE_TIMEOUT_SEC + 60.0
    assert history_command[history_command.index("--timeout") + 1] == str(
        runner.PROBE_TIMEOUT_SEC
    )
    assert history_cap == runner.PROBE_TIMEOUT_SEC + 60.0
    assert history_command[history_command.index('--first-call') + 1] == 'recent_context'
    assert runner.COLD_RECALL_PROBE_TIMEOUT_SEC >= 900.0


def test_noop_runtime_identity_changes_when_installed_bytes_change(tmp_path) -> None:
    python = tmp_path / "runtime" / "Scripts" / "python.exe"
    package = tmp_path / "runtime" / "Lib" / "site-packages" / "daecore"
    python.parent.mkdir(parents=True)
    package.mkdir(parents=True)
    python.touch()
    module = package / "example.py"
    module.write_text("VALUE = 1\n", encoding="utf-8")

    before = payload_identity.installed_payload_identity(python)
    module.write_text("VALUE = 2\n", encoding="utf-8")
    after = payload_identity.installed_payload_identity(python)

    assert before is not None
    assert after is not None
    assert before != after


def test_update_refuses_an_incapable_baseline_before_seeding_its_state(
    tmp_path,
    monkeypatch,
) -> None:
    calls = []

    class Drive:
        def run(self, *args, **_kwargs):
            calls.append(args)
            return runner.Outcome(
                command=("daecore", *args),
                returncode=0,
                stdout="usage: daecore update",
                stderr="",
                duration_ms=1.0,
            )

        def record(self, *_args, **_kwargs):
            return None

        def probe_python(self, *_args, **_kwargs):
            pytest.fail('handoff probe must not run without --source')

    monkeypatch.setattr(update_exercise, "_seed_update_baseline", lambda *_args, **_kwargs: tmp_path / "python")
    monkeypatch.setattr(
        update_exercise,
        "_complete_baseline_state",
        lambda *_args, **_kwargs: pytest.fail("baseline state must not be created"),
    )

    assert update_exercise.exercise_update(
        Drive(),
        candidate_manifest=tmp_path / "candidate.json",
        baseline_manifest=tmp_path / "baseline.json",
        candidate_version="0.2.0",
        candidate_source=tmp_path,
    ) is False
    assert calls == [("update", "--help")]


def test_update_refuses_a_baseline_without_the_update_handoff(
    tmp_path,
    monkeypatch,
) -> None:
    calls = []

    class Drive:
        def run(self, *args, **_kwargs):
            calls.append(args)
            return runner.Outcome(
                command=('daecore', *args),
                returncode=0,
                stdout='usage: daecore update --source PATH',
                stderr='',
                duration_ms=1.0,
            )

        def probe_python(self, *_args, **_kwargs):
            return runner.Outcome(
                command=('python', '-c', 'probe'),
                returncode=1,
                stdout='',
                stderr='ImportError',
                duration_ms=1.0,
            )

        def record(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr(update_exercise, '_seed_update_baseline', lambda *_args, **_kwargs: tmp_path / 'python')
    monkeypatch.setattr(
        update_exercise,
        '_complete_baseline_state',
        lambda *_args, **_kwargs: pytest.fail('baseline state must not be created'),
    )

    assert update_exercise.exercise_update(
        Drive(),
        candidate_manifest=tmp_path / 'candidate.json',
        baseline_manifest=tmp_path / 'baseline.json',
        candidate_version='0.2.0',
        candidate_source=tmp_path,
    ) is False
    assert calls == [('update', '--help')]


def _managed_baseline(tmp_path, monkeypatch, *, payload='d' * 64, fingerprint='f' * 32):
    """A baseline whose first-run setup selects a managed runtime holding ``payload``."""
    managed = tmp_path / 'home' / 'runtime' / 'daecore-0.1.0' / 'Scripts' / 'python.exe'
    monkeypatch.setattr(runner, 'workspace_seed', lambda _path: None)
    monkeypatch.setattr(host_wiring, 'record_host_setup', lambda *_args, **_kwargs: True)
    monkeypatch.setattr(payload_identity, 'manifest_payload_identity', lambda _manifest: 'd' * 64)
    monkeypatch.setattr(
        payload_identity, 'installed_payload_identity',
        lambda python: payload if python == managed else None,
    )
    monkeypatch.setattr(
        payload_identity, 'runtime_fingerprint_readback',
        lambda _drive, python: (
            runner.Outcome(command=('python', '-c'), returncode=0, stdout='', stderr='', duration_ms=1.0),
            fingerprint if python == managed else None,
        ),
    )
    monkeypatch.setattr(
        sandbox, 'wait_for_owned_daemon',
        lambda _box: {'pid': 4242, 'runtime_fingerprint': 'f' * 32},
    )
    return managed


@pytest.mark.parametrize('accelerator', ['cpu', 'cuda', 'vulkan', 'metal'])
def test_update_keeps_only_its_sandbox_daemon_running_before_promotion(
    tmp_path,
    monkeypatch,
    accelerator,
) -> None:
    from daecore.setup.cli import parse_args as parse_setup

    calls = []
    unpinned = []
    rows = []
    managed = _managed_baseline(tmp_path, monkeypatch)

    class Drive:
        box = SimpleNamespace(
            root=tmp_path, workspace=tmp_path, port=61234,
            venv_python=tmp_path / 'pipx' / 'Scripts' / 'python.exe',
        )

        def run(self, *args, **kwargs):
            if args[0] == 'setup':
                parse_setup(list(args[1:]))
            calls.append(args)
            if not kwargs.get('pin_dependencies', True):
                unpinned.append(args)
            output = (
                '{"ok":true,"items":[{"channel":"memory",'
                '"excerpt":"promotaris"}]}'
                if args[:4] == ('search', 'promotaris', '--type', 'memory')
                else json.dumps({
                    'schema_version': STATUS_SCHEMA_VERSION, 'ok': True,
                    'inventory': {'corpus': {'state': 'available', 'error': None,
                                            'data': {'generation': 1, 'chunks': 1}}},
                    'daemon': {
                        'state': 'running',
                        'recall_ready': True,
                        'attachments': {'keep_running': True},
                    },
                })
                if args == ('status', '--json')
                else ''
            )
            deferred = args[:1] == ('add',)
            return runner.Outcome(
                command=('daecore', *args),
                returncode=4 if deferred else 0,
                stdout=output,
                stderr=(
                    'workspace registration retained; index build deferred to '
                    'offline maintenance; fix: daecore refresh'
                    if deferred
                    else ''
                ),
                duration_ms=1.0,
            )

        def step(self, *_args, **_kwargs):
            return None

        def assert_names(self, *_args, **_kwargs):
            return SimpleNamespace(status=STATUS_PASSED)

        def record(self, name, **fields):
            rows.append((name, fields))

        def active_runtime_python(self):
            return managed

        def retain_for_diagnosis(self, *_args, **_kwargs):
            pytest.fail('a complete baseline must not retain diagnosis state')

    monkeypatch.setattr(
        daemon_readiness,
        'port_settles',
        lambda *_args, **_kwargs: calls.append(('port_probe',)) or True,
    )

    assert update_exercise._seed_update_baseline(
        Drive(), token='promotaris', baseline_manifest=tmp_path / 'baseline.json',
        accelerator=accelerator,
    ) == managed
    # The predecessor's setup takes hosts or an accelerator, not both, and only
    # first-run setup can create the runtime the second one changes.
    assert calls[0] == ('setup', '--yes', '--host', 'codex', '--skip', 'refresh', '--skip', 'doctor')
    assert calls[1] == ('setup', '--accelerator', accelerator)
    # Both forms of same-release setup can activate installed bytes; every
    # source update still resolves the dependency through the pin.
    assert unpinned == [calls[0], calls[1]]
    assert calls[2] == ('add', str(tmp_path), '--yes')
    assert calls[3] == ('remember', 'The promotaris marker must survive installed-runtime promotion.')
    assert calls[4] == ('refresh',)
    assert calls[5] == ('status', '--json')
    assert calls[6] == ('search', 'promotaris', '--type', 'memory', '--json')
    assert calls[-3:] == [
        ('restart',),
        ('port_probe',),
        ('status', '--json'),
    ]
    managed_row = next(fields for name, fields in rows if name == 'baseline_managed_runtime')
    assert managed_row['status'] == STATUS_PASSED
    assert managed_row['data']['managed_runtime'] == 'daecore-0.1.0'
    workspace_row = next(
        fields for name, fields in rows if name == 'baseline_workspace_absorbed'
    )
    assert workspace_row['status'] == STATUS_PASSED
    assert workspace_row['data']['repair_required'] is True
    assert [name for name, _fields in rows[-3:]] == [
        'baseline_index_ready',
        'baseline_memory_readback',
        'baseline_daemon_running_for_update',
    ]
    assert rows[-1][0] == 'baseline_daemon_running_for_update'
    assert rows[-1][1]['status'] == STATUS_PASSED
    assert rows[-1][1]['data']['port_bound'] is True
    assert rows[-1][1]['data']['status']['keep_running'] is True
    assert rows[-1][1]['data']['managed_runtime_fingerprint'] == 'f' * 32


@pytest.mark.parametrize('defect', [
    'no_selection', 'other_payload', 'no_expected_payload', 'seed_daemon', 'profile_failed',
])
def test_the_baseline_must_serve_from_a_managed_runtime_with_its_payload(tmp_path, monkeypatch, defect):
    """A rollback restores ``runtime/current``, so the predecessor must be selected there."""
    calls = []
    rows = []
    managed = _managed_baseline(
        tmp_path, monkeypatch,
        payload='e' * 64 if defect == 'other_payload' else 'd' * 64,
        fingerprint='a' * 32 if defect == 'seed_daemon' else 'f' * 32,
    )
    if defect == 'no_expected_payload':
        # An unreadable manifest must not match a runtime whose payload is unreadable too.
        monkeypatch.setattr(payload_identity, 'manifest_payload_identity', lambda _manifest: None)
        monkeypatch.setattr(payload_identity, 'installed_payload_identity', lambda _python: None)

    class Drive:
        box = SimpleNamespace(
            root=tmp_path, workspace=tmp_path, port=61234,
            venv_python=tmp_path / 'pipx' / 'Scripts' / 'python.exe',
        )

        def run(self, *args, **_kwargs):
            calls.append(args)
            failed = defect == 'profile_failed' and args == ('setup', '--accelerator', 'cpu')
            output = {
                ('status', '--json'): json.dumps({
                    'schema_version': STATUS_SCHEMA_VERSION, 'ok': True,
                    'inventory': {'corpus': {'state': 'available', 'error': None,
                                            'data': {'generation': 1, 'chunks': 1}}},
                    'daemon': {'state': 'running', 'recall_ready': True, 'attachments': {'keep_running': True}},
                }),
                ('search', 'promotaris', '--type', 'memory', '--json'):
                    '{"ok":true,"items":[{"channel":"memory","excerpt":"promotaris"}]}',
            }.get(args, '')
            return runner.Outcome(
                command=('daecore', *args), returncode=1 if failed else 0, stdout=output, stderr='',
                duration_ms=1.0,
            )

        def step(self, name, outcome, **_kwargs):
            rows.append((name, {'status': STATUS_PASSED if outcome.accepted else STATUS_FAILED}))

        def record(self, name, **fields):
            rows.append((name, fields))

        def active_runtime_python(self):
            return None if defect == 'no_selection' else managed

        def retain_for_diagnosis(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr(daemon_readiness, 'port_settles', lambda *_args, **_kwargs: True)

    assert update_exercise._seed_update_baseline(
        Drive(), token='promotaris', baseline_manifest=tmp_path / 'baseline.json',
    ) is None
    name, fields = rows[-1]
    assert fields['status'] == STATUS_FAILED
    if defect == 'seed_daemon':
        assert name == 'baseline_daemon_running_for_update'
    elif defect == 'profile_failed':
        # Nothing else runs in a predecessor that could not prepare its runtime.
        assert name == 'baseline_execution_profile'
        assert [call[0] for call in calls] == ['setup', 'setup']
    else:
        # Nothing is seeded into a predecessor that is not the managed baseline.
        assert name == 'baseline_managed_runtime'
        assert [call[0] for call in calls] == ['setup', 'setup']


@pytest.mark.parametrize(
    'accelerator,reported_before,reported_after,failure',
    [
        ('cpu', 'cpu', 'cpu', None),
        ('cuda', 'cpu', 'cpu', 'baseline_pipeline_snapshot'),
        ('cpu', 'cpu', 'cuda', 'candidate_pipeline_convergence'),
    ],
)
def test_update_checks_baseline_profile_before_update_then_noop_and_doctor(
    tmp_path,
    monkeypatch,
    accelerator,
    reported_before,
    reported_after,
    failure,
) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='candidate'\n")
    calls = []
    rows = []
    servers = []
    home = tmp_path / "home"
    runtime_root = home / "runtime" / "daecore-9.9.9"
    active_python = runtime_root / "Scripts" / "python.exe"
    # The promoted runtime's relay and its published stable copy agree.
    promoted_relay = runtime_root / "Lib" / "site-packages" / "daecore" / "relay.py"
    promoted_relay.parent.mkdir(parents=True)
    promoted_relay.write_text("# relay\n", encoding="utf-8")
    stable_relay = sandbox.stable_relay(SimpleNamespace(profile=tmp_path / 'profile'))
    stable_relay.parent.mkdir(parents=True)
    stable_relay.write_text("# relay\n", encoding="utf-8")

    class Drive:
        receipt = SimpleNamespace(open_claim=lambda **_kwargs: None)
        box = SimpleNamespace(port=61234, home=home, root=tmp_path, profile=tmp_path / 'profile')

        def run(self, *args, **kwargs):
            calls.append(args)
            if args == ("update", "--help"):
                output = "usage: daecore update --source PATH"
            elif args[0] == "update":
                output = "Daecore is already up to date" if len([
                    call for call in calls if call and call[0] == "update"
                ]) > 2 else "Daecore is updated"
            elif args == ("status", "--json"):
                output = json.dumps({
                    "daemon": {
                        "state": "running",
                        "recall_ready": True,
                        "pid": 4242,
                        "runtime_fingerprint": "f" * 32,
                        "attachments": {"keep_running": True},
                    },
                })
            elif args == ("search", "promotaris", "--type", "memory", "--json"):
                output = json.dumps({
                    "ok": True,
                    "items": [{"channel": "memory", "excerpt": "promotaris"}],
                })
            elif args == ("doctor", "--json"):
                output = json.dumps(_doctor_campaign_payload())
            else:
                output = ""
            return runner.Outcome(
                command=("daecore", *args),
                returncode=0,
                stdout=output,
                stderr="",
                duration_ms=1.0,
                accept=kwargs.get("accept", (0,)),
            )

        def probe_python(self, *_args, **_kwargs):
            return runner.Outcome(
                command=("python", "-c"),
                returncode=0,
                stdout='{"runtime_update_protocol": 1}\n',
                stderr="",
                duration_ms=1.0,
            )

        def probe_mcp(self, **kwargs):
            calls.append(("probe_mcp",))
            servers.append(kwargs.get("server"))
            return (
                runner.Outcome(
                    command=("mcp-probe",),
                    returncode=0,
                    stdout="{}",
                    stderr="",
                    duration_ms=1.0,
                ),
                {
                    "initialized": True,
                    "required_tools_present": True,
                    "first_call_started": 1,
                    "first_call_completed": 1,
                    "first_call_ok": True,
                    "health_ok": True,
                },
            )

        def active_runtime_python(self):
            return active_python

        def verify_installed_distribution(self, **_kwargs):
            return None

        def prove_not_shadowed(self, **_kwargs):
            return None

        def prove_payload_equivalence(self, *_args, **_kwargs):
            return None

        def step(self, *_args, **_kwargs):
            return None

        def record(self, name, **fields):
            rows.append((name, fields))

        def retain_for_diagnosis(self, *_args, **_kwargs):
            pytest.fail("a passing update must not retain diagnosis state")

    monkeypatch.setattr(equivalence, 'freeze_candidate_source', lambda *args: tmp_path)
    from test_update_pipelines import complete_pipeline

    predecessor = home / "runtime" / "daecore-0.1.0" / "Scripts" / "python.exe"
    readers = []

    def readback(_drive, **kwargs):
        before = kwargs.get('python') == predecessor
        readers.append(kwargs.get('python'))
        snapshot = complete_pipeline()
        snapshot['profile_mode'] = reported_before if before else reported_after
        return runner.Outcome(command=('python', '-c'), returncode=0, stdout='{}', stderr='', duration_ms=1.0), snapshot

    monkeypatch.setattr(
        update_pipeline, 'update_pipeline_readback', readback,
    )
    # The rollback drills have their own tests (test_rollback_rehearsal.py);
    # here they run between the frozen source and the forward update.
    rehearsed = []

    def rollbacks(_drive, *, before_state, **kwargs):
        rehearsed.append(kwargs)
        return before_state

    monkeypatch.setattr(update_drills, 'exercise_forced_rollbacks', rollbacks)
    monkeypatch.setattr(update_drills, 'real_search_ran', lambda *_args: True)
    # The independent storage rehearsal tests own the real holder and probes.
    # This orchestration test proves they surround the forward update, only
    # after all rollback drills have completed.
    storage_calls = []
    holder = object()

    @contextlib.contextmanager
    def hold(_drive, runtime):
        assert rehearsed and runtime == predecessor
        storage_calls.append('entered')
        try:
            yield holder
        finally:
            storage_calls.append('exited')

    def storage(_drive, held, **callbacks):
        assert held is holder
        assert callbacks['read_state'] is update_pipeline.update_pipeline_readback
        assert callbacks['state_problems'] is update_pipeline.unchanged_pipeline_problems
        storage_calls.append('verified')
        return True

    monkeypatch.setattr(storage_rehearsal, 'predecessor_process', hold)
    monkeypatch.setattr(storage_rehearsal, 'exercise', storage)
    seeded_modes = []

    def seed(_drive, **kwargs):
        seeded_modes.append(kwargs['accelerator'])
        return predecessor

    monkeypatch.setattr(update_exercise, "_seed_update_baseline", seed)
    host = (("python.exe", "relay.py"), {"DAECORE_DAEMON_PORT": "61234"})
    monkeypatch.setattr(host_wiring, "host_mcp_command", lambda _drive: host)
    monkeypatch.setattr(
        payload_identity, "installed_payload_identity", lambda _python: "d" * 64,
    )
    monkeypatch.setattr(
        payload_identity, "manifest_payload_identity", lambda _manifest: "d" * 64,
    )
    monkeypatch.setattr(
        payload_identity,
        "runtime_fingerprint_readback",
        lambda _drive, _python: (
            runner.Outcome(
                command=("python", "-c"),
                returncode=0,
                stdout="f" * 32,
                stderr="",
                duration_ms=1.0,
            ),
            "f" * 32,
        ),
    )
    monkeypatch.setattr(
        sandbox,
        "wait_for_owned_daemon",
        lambda _box: {
            "pid": 4242,
            "runtime_fingerprint": "f" * 32,
        },
    )
    monkeypatch.setattr(
        daemon_readiness, "port_settles", lambda *_args, **_kwargs: True,
    )

    passed = update_exercise.exercise_update(
        Drive(),
        candidate_manifest=tmp_path / "candidate.json",
        baseline_manifest=tmp_path / "baseline.json",
        candidate_version="0.2.0",
        candidate_source=tmp_path,
        accelerator=accelerator,
    )
    assert seeded_modes == [accelerator]
    # The baseline snapshot is read in the predecessor's managed runtime.
    assert readers[0] == predecessor
    if failure:
        assert passed is False
        if failure == 'baseline_pipeline_snapshot':
            assert calls == [('update', '--help')]
        else:
            assert calls == [('update', '--help'), ('update', '--source', str(tmp_path.resolve()))]
        assert rows[-1][0] == failure
        assert rows[-1][1]['status'] == STATUS_FAILED
        return
    assert passed is True
    assert storage_calls == ['entered', 'verified', 'exited']
    assert rehearsed == [{
        'source': tmp_path, 'baseline_manifest': tmp_path / 'baseline.json',
        'candidate_manifest': tmp_path / 'candidate.json', 'predecessor': predecessor,
    }]
    update_calls = [call for call in calls if call and call[0] == "update"]
    assert update_calls[1:] == [
        ("update", "--source", str(tmp_path.resolve())),
        ("update", "--source", str(tmp_path.resolve())),
    ]
    assert ("restart",) not in calls
    first_update_index = calls.index(update_calls[1])
    mcp_index = calls.index(("probe_mcp",))
    status_indexes = [
        index for index, call in enumerate(calls)
        if call == ("status", "--json")
    ]
    repeated_index = max(
        index for index, call in enumerate(calls) if call and call[0] == "update"
    )
    search_index = calls.index(("search", "promotaris", "--type", "memory", "--json"))
    assert len(status_indexes) == 3
    assert (
        first_update_index
        < status_indexes[0]
        < mcp_index
        < status_indexes[1]
        < repeated_index
        < search_index
        < status_indexes[2]
        < calls.index(("doctor", "--json"))
    )
    assert any(name == "candidate_daemon_continuity" for name, _fields in rows)
    continuity = next(
        fields for name, fields in rows if name == "candidate_daemon_continuity"
    )
    assert continuity["data"]["daemon_matches_candidate"] is True
    # The first request after the update runs the host's relay command.
    assert servers == [host[0]]
    assert [name for name, _fields in rows[-2:]] == [
        "post_update_memory_readback",
        "candidate_doctor_campaign",
    ]


class _Receipt:
    def __init__(self) -> None:
        self.opened = []
        self.measured = []

    def open_claim(self, **fields) -> None:
        self.opened.append(fields)

    def measure(self, **fields) -> dict:
        self.measured.append(fields)
        return dict(fields)


def test_enable_is_followed_by_a_real_demand_before_listener_proof(
    monkeypatch,
    verify_installation,
) -> None:
    calls: list[tuple[str, ...]] = []
    records: list[str] = []
    probes: list[int] = []
    probe_kwargs: list[dict] = []
    receipt = _Receipt()

    class Drive:
        box = SimpleNamespace(port=61234)

        def __init__(self) -> None:
            self.receipt = receipt

        def run(self, *args, **kwargs):
            calls.append(args)
            output = json.dumps({'ok': True, 'items': [{'channel': 'memory', 'excerpt': 'zarvintel'}]})
            return runner.Outcome(
                command=("daecore", *args),
                returncode=0,
                stdout=output if args[0] == 'search' else '{}',
                stderr="",
                duration_ms=1.0,
                accept=kwargs.get("accept", (0,)),
            )

        def probe_mcp(self, **kwargs):
            probes.append(len(calls))
            probe_kwargs.append(kwargs)
            payload = {**_passing_probe(), "first_call": kwargs.get("first_call")}
            return (
                runner.Outcome(
                    command=("mcp-probe",),
                    returncode=0,
                    stdout=json.dumps(payload),
                    stderr="",
                    duration_ms=1.0,
                ),
                payload,
            )

        def installed_transport_contract(self):
            return _transport_contract()

        def step(self, name, *_args, **_kwargs):
            records.append(name)

        def record(self, name, **_kwargs):
            records.append(name)

        def measure(self, *_args, **_kwargs):
            return None

        def attach_diagnosis(self, *_args, **_kwargs):
            pytest.fail("the healthy lifecycle must not retain diagnosis")

        def retain_for_diagnosis(self, *_args, **_kwargs):
            pytest.fail("the healthy lifecycle must not retain diagnosis")

    monkeypatch.setattr(
        verify_installation.sandbox,
        "wait_for_owned_daemon",
        lambda *_args, **_kwargs: {"pid": 42},
    )
    monkeypatch.setattr(
        daemon_lifecycle,
        "port_settles",
        lambda *_args, **_kwargs: True,
    )
    # The kill switch freed the port, so the cold probe's precondition holds.
    monkeypatch.setattr(daemon_readiness, "port_settles", lambda *_args, **_kwargs: False)

    operations_unfenced, daemon_ready = (
        daemon_lifecycle.exercise_daemon_lifecycle(
            Drive(), SimpleNamespace(repeats=1), index_published=True,
        )
    )

    assert operations_unfenced is True
    assert daemon_ready is True
    second_enable = max(index for index, call in enumerate(calls) if call == ("enable",))
    assert calls[second_enable + 1] == (
        "search", "zarvintel", "--type", "memory", "--json",
    )
    # The cold launcher probe is the first daemon-backed read after enable,
    # ahead of the CLI demand read, and it banks the release cold recall.
    assert probes == [second_enable + 1]
    # Release asks for a real recall over the seeded query, the same query the
    # warm CLI recall measures, so the admission rule compares like with like.
    assert probe_kwargs == [
        {"first_call": "recall", "query": runner.SEEDED_RECALL_QUERY},
    ]
    assert records.index("first_mcp_recall") < records.index("daemon_demand_after_enable")
    assert "unauthenticated_routes_refused" in records
    assert "daemon_demand_after_enable" in records
    assert "daemon_listening_after_restore" in records
    cold = [row for row in receipt.measured if row["name"] == "recall_cold"]
    assert len(cold) == 1
    assert cold[0]["samples"] == [42.0]
    assert cold[0]["threshold"] is None
    assert "(recall)" in cold[0]["notes"]


@pytest.mark.parametrize('mode', ['cpu', 'metal'])
def test_release_bootstraps_before_selecting_the_wheel_owned_profile(
    tmp_path,
    verify_installation,
    mode,
) -> None:
    calls: list[tuple[str, ...]] = []
    records = []

    class StopAfterInstall(Exception):
        pass

    class Drive:
        box = SimpleNamespace(workspace=tmp_path)

        def run(self, *args, **kwargs):
            calls.append(args)
            if args == ('status',):
                raise StopAfterInstall
            status = {'daemon': {'execution_profile': {
                'mode': mode,
                'requested_mode': mode if ('setup', '--accelerator', mode) in calls else 'auto',
            }}}
            return runner.Outcome(
                command=("daecore", *args),
                returncode=0,
                stdout=json.dumps(status) if args == ('status', '--json') else '0.2.0',
                stderr="",
                duration_ms=1.0,
                accept=kwargs.get("accept", (0,)),
            )

        def step(self, *_args, **_kwargs):
            return None

        def record(self, name, **fields):
            records.append((name, fields['status']))

    with pytest.raises(StopAfterInstall):
        lifecycle.exercise_lifecycle(
            Drive(), SimpleNamespace(repeats=1, accelerator=mode), candidate_wheel=tmp_path / 'candidate.whl',
        )

    setup_calls = [call for call in calls if call[0] == 'setup']
    assert setup_calls == [('setup', '--yes', '--host', 'codex'), ('setup', '--accelerator', mode)]
    if mode == 'metal':
        assert records == [('metal_auto_selection', STATUS_PASSED), ('metal_explicit_selection', STATUS_PASSED)]


class _QuickDrive:
    def __init__(self, tmp_path: Path, payload: dict[str, object]) -> None:
        profile = tmp_path / "profile"
        codex = profile / "codex"
        codex.mkdir(parents=True)
        home = tmp_path / "home"
        relay = sandbox.stable_relay(SimpleNamespace(profile=profile))
        relay.parent.mkdir(parents=True)
        relay.write_text("# relay", encoding="utf-8")
        from tests._helpers.relay_install import relay_interpreters

        self.active, transport_python = relay_interpreters(tmp_path)
        daecore_exe = tmp_path / "bin" / "daecore.exe"
        daecore_exe.parent.mkdir()
        daecore_exe.touch()
        seed_daecore_exe = (
            tmp_path / "pipx" / "venvs" / "daecore" / "Scripts" / "daecore.exe"
        )
        seed_daecore_exe.parent.mkdir(parents=True)
        seed_daecore_exe.touch()
        (codex / "config.toml").write_text(
            "[mcp_servers.daecore]\n"
            f"command = '{transport_python.as_posix()}'\n"
            f"args = ['{relay.as_posix()}']\n"
            "[mcp_servers.daecore.env]\n"
            "DAECORE_DAEMON_PORT = '61234'\n"
            f"DAECORE_CLI = '{seed_daecore_exe.as_posix()}'\n",
            encoding="utf-8",
        )
        (codex / "AGENTS.md").write_text(
            "Continuity constitution · digest 0123456789abcdef\n",
            encoding="utf-8",
        )
        self.box = SimpleNamespace(
            port=61234,
            workspace=tmp_path,
            profile=profile,
            home=home,
            daecore_exe=daecore_exe,
            seed_daecore_exe=seed_daecore_exe,
        )
        self.receipt = _Receipt()
        self.payload = payload
        self.records = []
        self.probes = 0
        self.diagnoses = []

    def probe_mcp(self, **kwargs):
        self.probes += 1
        self.probe_kwargs = kwargs
        return (
            runner.Outcome(
                command=("python", "mcp_probe.py"),
                returncode=0,
                stdout=json.dumps(self.payload),
                stderr="",
                duration_ms=12.0,
            ),
            self.payload,
        )

    def installed_transport_contract(self):
        return _transport_contract()

    def active_runtime_python(self):
        return self.active

    def probe_python(self, script, *, python=None, **kwargs):
        evidence = {'level': 'held', 'protections': dict.fromkeys(document_reader.PROTECTIONS, 'denied'),
                    'formats': dict.fromkeys(document_reader.FORMATS, True)}
        return runner.Outcome(('python', '-c', script), 0, json.dumps(evidence) if python else '', '', 1.0)

    def run(self, *args, **_kwargs):
        from daecore.memory.evidence_inspection import inspect_evidence
        from daecore.memory.records.schema import MemoryRecord
        from tests._helpers.evidence_ids import mem_ref
        from tests._helpers.inspection import CurrentInspectionStore

        memory = MemoryRecord(
            id=mem_ref('verifier-fixture'), content='The quoralis marker proves durable installed-runtime readback.',
        )
        outputs = {
            (
                "setup", "--yes", "--host", "codex",
                "--skip", "refresh", "--skip", "doctor",
            ): "partial installation configured",
            ("remember", "The quoralis marker proves durable installed-runtime readback.", "--json"): json.dumps({
                'ok': True, 'memory_id': memory.id,
            }),
            ("search", "--inspect", memory.id, "--json"): json.dumps({
                "ok": True, 'inspection': inspect_evidence(memory.id, store=CurrentInspectionStore(memory)),
            }),
            ("doctor", "--json"): json.dumps(_doctor_campaign_payload()),
        }
        assert args in outputs
        accepted = _kwargs.get("accept", (0,))
        returncode = 4 if args[0] == "setup" else 0
        return runner.Outcome(
            command=("daecore", *args),
            returncode=returncode,
            stdout=outputs[args],
            stderr="",
            duration_ms=4.0,
            accept=accepted,
        )

    def record(self, name, **fields):
        self.records.append((name, fields))

    def step(self, name, outcome, **_fields):
        self.records.append((
            name,
            {"status": STATUS_PASSED if outcome.accepted else STATUS_FAILED},
        ))

    def assert_names(self, name, outcome, expected, **_fields):
        status = (
            STATUS_PASSED
            if expected.casefold() in (outcome.stdout + outcome.stderr).casefold()
            else STATUS_FAILED
        )
        self.records.append((name, {"status": status}))

    def retain_for_diagnosis(self, outcome):
        self.diagnoses.append(outcome)

    def attach_diagnosis(self, label, source):
        self.diagnoses.append((label, source))


_PUBLIC_HEALTH_FIELDS = [
    "drain", "pid", "protocol_version", "runtime_fingerprint", "started_at", "version",
]
_UNAUTHENTICATED_KIND = "daecore.transport.unauthenticated"


def _transport_contract() -> dict[str, object]:
    return {
        "public_health_fields": list(_PUBLIC_HEALTH_FIELDS),
        "unauthenticated_kind": _UNAUTHENTICATED_KIND,
    }


def _passing_probe() -> dict[str, object]:
    return {
        "initialized": True,
        "required_tools_present": True,
        "first_call_started": 1,
        "first_call_completed": 1,
        "first_call_ms": 42.0,
        "first_call_ok": True,
        "health_ok": True,
        "unauthenticated_routes": {
            f"{method} {path}": expected
            for method, path, expected in runner.UNAUTHENTICATED_ROUTE_SWEEP
        },
        "public_health_keys": list(_PUBLIC_HEALTH_FIELDS),
        "mcp_refusal_kind": _UNAUTHENTICATED_KIND,
    }


def test_quick_profile_probes_the_first_call_once_after_a_cold_boundary(
    tmp_path,
    monkeypatch,
) -> None:
    drive = _QuickDrive(tmp_path, _passing_probe())
    monkeypatch.setattr(daemon_readiness, "port_settles", lambda *_a, **_k: False)

    assert lifecycle.exercise_quick(drive) is True
    assert drive.probes == 1
    assert drive.diagnoses == []
    records = dict(drive.records)
    assert records[profiles.READER_SCENARIO]["status"] == STATUS_PASSED
    assert records["doctor_campaign"]["data"]["health_record_wait"]["returncode"] == 0
    first = records["first_mcp_recall"]
    assert first["status"] == STATUS_PASSED
    assert first["data"]["first_call_started"] == 1
    assert first["data"]["first_call_completed"] == 1
    # The route sweep evidence lives in its own step, not the recall's.
    assert "unauthenticated_routes" not in first["data"]
    sweep = records["unauthenticated_routes_refused"]
    assert sweep["status"] == STATUS_PASSED
    assert sweep["data"]["mismatched"] == []
    assert sweep["data"]["route_count"] == len(runner.UNAUTHENTICATED_ROUTE_SWEEP)
    # Quick checks cold first contact without recording a latency measurement.
    assert [row["name"] for row in drive.receipt.measured] == []


@pytest.mark.parametrize("failed", ["reader", "wait", "doctor"])
def test_quick_keeps_the_reader_and_doctor_results_independent(tmp_path, monkeypatch, failed):
    drive = _QuickDrive(tmp_path, _passing_probe())
    monkeypatch.setattr(daemon_readiness, "port_settles", lambda *_a, **_k: False)
    probe = drive.probe_python

    def reply(script, **kwargs):
        result = probe(script, **kwargs)
        if failed == "reader" and kwargs.get("python"):
            return replace(result, stdout='{"level":"moment"}')
        if failed == "wait" and not kwargs.get("python"):
            return replace(result, returncode=1)
        return result

    drive.probe_python = reply
    if failed == "doctor":
        run = drive.run
        def missing_record(*args, **kwargs):
            if args == ("doctor", "--json"):
                return runner.Outcome(args, 1, '{"evidence_persisted":false}', '', 1)
            return run(*args, **kwargs)
        drive.run = missing_record
    assert not lifecycle.exercise_quick(drive)
    records = dict(drive.records)
    assert records[profiles.READER_SCENARIO]["status"] == (STATUS_FAILED if failed == "reader" else STATUS_PASSED)
    assert records["doctor_campaign"]["status"] == (STATUS_PASSED if failed == "reader" else STATUS_FAILED)
    assert (("daemon-boot.log", drive.box.home / "daemon-boot.log") in drive.diagnoses) == (failed != "reader")


@pytest.mark.parametrize("cut", [None, ("POST", "/attach")])
def test_probe_route_sweep_keeps_statuses_key_names_and_refusal_kind_only(tmp_path, monkeypatch, cut) -> None:
    """The probe's credential-free sweep records no response content, and an
    answer cut short fails its own route without losing the others."""
    import http.server
    import threading

    class _Daemon(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return None

        def _reply(self, status: int, body: dict) -> None:
            payload = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            # A cut route promises more body than it sends before the connection closes.
            short = 16 if (self.command, self.path) == cut else 0
            self.send_header("Content-Length", str(len(payload) + short))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path != "/health":
                self._reply(401, {"error": "unauthenticated"})
                return
            self._reply(200, {"pid": 7, "version": "0.2.0", "secret": "never-recorded"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            if self.path == "/mcp":
                self._reply(401, {
                    "jsonrpc": "2.0", "id": 1,
                    "error": {"code": -32001, "message": "reconnect", "data": {
                        "kind": _UNAUTHENTICATED_KIND, "reconnect_required": True,
                    }},
                })
            elif self.path == "/attach/challenge":
                self._reply(400, {"error": "invalid challenge nonce"})
            else:
                self._reply(401, {"error": "unauthenticated"})

        def do_DELETE(self):
            # Streamable-HTTP session termination sits behind the same gate.
            self._reply(401, {"error": "unauthenticated"})

    server = http.server.HTTPServer(("127.0.0.1", 0), _Daemon)
    from tests._helpers.daemon_tls import tls_context

    certificate, context = tls_context()
    server.socket = context.wrap_socket(server.socket, server_side=True)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    (tmp_path / 'daemon.pid').write_text(json.dumps({
        'schema': 3, 'host': '127.0.0.1', 'port': server.server_port,
        'tls_certificate': certificate,
    }))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        routes = [
            (method, path) for method, path, _expected in runner.UNAUTHENTICATED_ROUTE_SWEEP
        ]
        swept = mcp_probe._sweep_unauthenticated_routes(server.server_address[1], routes)
    finally:
        server.shutdown()
        server.server_close()

    expected = {
        f"{method} {path}": status
        for method, path, status in runner.UNAUTHENTICATED_ROUTE_SWEEP
    }
    if cut is not None:
        expected[" ".join(cut)] = "error:IncompleteRead after 401"
    assert swept["unauthenticated_routes"] == expected
    assert swept["public_health_keys"] == ["pid", "secret", "version"]
    assert swept["mcp_refusal_kind"] == _UNAUTHENTICATED_KIND
    assert "never-recorded" not in json.dumps(swept)
    assert mcp_probe._parse_route("POST:/mcp") == ("POST", "/mcp")
    assert mcp_probe._parse_route("DELETE:/mcp") == ("DELETE", "/mcp")
    with pytest.raises(Exception, match="METHOD:/path"):
        mcp_probe._parse_route("PUT:/mcp")


@pytest.mark.parametrize("answer", [200, "error:ConnectionResetError"])
def test_quick_profile_fails_when_a_route_answers_without_a_credential(
    tmp_path,
    monkeypatch,
    answer,
) -> None:
    payload = _passing_probe()
    payload["unauthenticated_routes"] = {
        **payload["unauthenticated_routes"], "POST /admin/replace": answer,
    }
    drive = _QuickDrive(tmp_path, payload)
    monkeypatch.setattr(daemon_readiness, "port_settles", lambda *_a, **_k: False)

    assert lifecycle.exercise_quick(drive) is False
    sweep = dict(drive.records)["unauthenticated_routes_refused"]
    assert sweep["status"] == STATUS_FAILED
    assert sweep["data"]["mismatched"] == ["POST /admin/replace"]
    assert sweep["data"]["answered"] == {"POST /admin/replace": answer}
    assert repr(answer) in sweep["detail"]
    assert sweep["data"]["public_health_keys_match"] is True


def test_quick_profile_fails_when_public_health_leaks_a_field(
    tmp_path,
    monkeypatch,
) -> None:
    payload = _passing_probe()
    payload["public_health_keys"] = sorted([*_PUBLIC_HEALTH_FIELDS, "daecore_home"])
    drive = _QuickDrive(tmp_path, payload)
    monkeypatch.setattr(daemon_readiness, "port_settles", lambda *_a, **_k: False)

    assert lifecycle.exercise_quick(drive) is False
    sweep = dict(drive.records)["unauthenticated_routes_refused"]
    assert sweep["status"] == STATUS_FAILED
    assert sweep["data"]["mismatched"] == []
    assert sweep["data"]["public_health_keys_match"] is False
    assert sweep["data"]["public_health_leaked"] == ["daecore_home"]
    assert sweep["data"]["public_health_absent"] == []


def test_quick_profile_names_an_absent_public_field_as_absent_not_leaked(
    tmp_path,
    monkeypatch,
) -> None:
    payload = _passing_probe()
    payload["public_health_keys"] = [key for key in _PUBLIC_HEALTH_FIELDS if key != "drain"]
    drive = _QuickDrive(tmp_path, payload)
    monkeypatch.setattr(daemon_readiness, "port_settles", lambda *_a, **_k: False)

    assert lifecycle.exercise_quick(drive) is False
    sweep = dict(drive.records)["unauthenticated_routes_refused"]
    assert sweep["status"] == STATUS_FAILED
    assert sweep["data"]["public_health_leaked"] == []
    assert sweep["data"]["public_health_absent"] == ["drain"]


def test_a_failed_cold_probe_banks_no_recall_cold_sample() -> None:
    receipt = _Receipt()
    drive = SimpleNamespace(receipt=receipt)

    daemon_readiness._bank_recall_cold(drive, exact=False, payload={"first_call_ms": 42.0})
    daemon_readiness._bank_recall_cold(drive, exact=True, payload={"first_call_ms": True})
    daemon_readiness._bank_recall_cold(drive, exact=True, payload=None)

    assert [row["samples"] for row in receipt.measured] == [[], [], []]


def test_quick_profile_does_not_claim_cold_start_while_a_daemon_is_resident(
    tmp_path,
    monkeypatch,
) -> None:
    drive = _QuickDrive(tmp_path, _passing_probe())
    monkeypatch.setattr(daemon_readiness, "port_settles", lambda *_a, **_k: True)

    assert lifecycle.exercise_quick(drive) is False
    assert drive.probes == 0
    row = dict(drive.records)["daemon_absent_before_first_mcp_call"]
    assert row["status"] == STATUS_FAILED


def test_quick_profile_refuses_a_wrong_port_in_the_generated_host(tmp_path) -> None:
    drive = _QuickDrive(tmp_path, _passing_probe())
    config = drive.box.profile / "codex" / "config.toml"
    config.write_text(
        config.read_text(encoding="utf-8").replace("61234", "61235"),
        encoding="utf-8",
    )

    assert lifecycle.exercise_quick(drive) is False
    assert drive.probes == 0
    host = dict(drive.records)["host_setup"]
    assert host["status"] == STATUS_FAILED
    assert host["data"]["daemon_port_matches"] is False


@pytest.mark.parametrize("keychain", ["macos_keychain", "linux_keyring", None])
def test_the_keychain_probe_waits_for_the_runtime_first_setup_makes(monkeypatch, keychain) -> None:
    """The launcher has no keyring, so the probe runs once setup made the managed runtime."""
    order = []

    def setup(_drive, *arguments, **_options):
        order.append(arguments[0])
        return SimpleNamespace(ok=True)

    monkeypatch.setattr(host_wiring, "setup_installed", setup)
    drive = SimpleNamespace(
        macos_keychain=object() if keychain == "macos_keychain" else None,
        linux_keyring={} if keychain == "linux_keyring" else None,
        step=lambda name, _outcome, **_options: order.append(name),
        probe_python=lambda _script, **_options: order.append("probe") or SimpleNamespace(ok=True),
    )

    assert lifecycle.first_run_setup(drive, "cpu") is True
    probed = ["probe", f"{keychain}_roundtrip"] if keychain else []
    assert order == ["--yes", "daecore_install", *probed, "--accelerator", "execution_profile_setup"]


def test_a_failed_first_setup_keeps_the_service_boot_log(monkeypatch, tmp_path) -> None:
    """Setup that stops at "did not become ready" names no cause; the boot log in the sandbox does."""
    kept = []
    monkeypatch.setattr(host_wiring, "setup_installed",
                        lambda _drive, *arguments, **_options: SimpleNamespace(ok=arguments[0] != "--yes"))
    drive = SimpleNamespace(
        macos_keychain=None,
        box=SimpleNamespace(home=tmp_path),
        step=lambda *_arguments, **_options: None,
        attach_diagnosis=lambda label, source: kept.append((label, source)),
    )

    lifecycle.first_run_setup(drive, "cpu")

    assert kept == [("daemon-boot.log", tmp_path / "daemon-boot.log")]
