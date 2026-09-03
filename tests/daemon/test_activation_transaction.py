"""Runtime activation's complete transaction and failure matrix.
Every case ends in real home-state reads of the pointer, profile record,
journal, rollback marker, runtime inventory, and event log.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from daecore import paths
from daecore.daemon import activation, runtime
from daecore.daemon import update as daemon_update
from daecore.daemon.update import InstallOutcome
from daecore.inference import profile as execution_profile

pytestmark = pytest.mark.usefixtures("_activation_home")

_EXE_SUFFIX = ".exe" if os.name == "nt" else ""
_SCRIPTS = "Scripts" if os.name == "nt" else "bin"


@pytest.fixture
def _activation_home(tmp_path, monkeypatch):
    home = tmp_path / "daecore-home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    execution_profile.invalidate_cache()
    yield home
    execution_profile.invalidate_cache()


def _runtime_root() -> Path:
    root = paths.home() / "runtime"
    root.mkdir(parents=True, exist_ok=True)
    return root


class TestWaitForDaemonAbsence:
    """Down means the status snapshot reports no daemon AND the port is free."""

    @staticmethod
    def _endpoint(monkeypatch, *, explicit: bool, alive_polls: int):
        from daecore.scripts import mcp_launcher

        tcp_polls: list[int] = []

        def tcp_alive(_host, _port, timeout=2.0):
            tcp_polls.append(len(tcp_polls))
            return len(tcp_polls) <= alive_polls

        monkeypatch.setattr(
            mcp_launcher, "resolve_daemon_endpoint",
            lambda: ("http://127.0.0.1:7424", "127.0.0.1", 7424, explicit),
        )
        monkeypatch.setattr(mcp_launcher, "_tcp_alive", tcp_alive)
        monkeypatch.setattr(
            "daecore.daemon.status.build_snapshot", lambda: {"alive": False},
        )
        monkeypatch.setattr(activation.time, "sleep", lambda _seconds: None)
        return tcp_polls

    def test_waits_for_the_listener_to_release_the_port(self, monkeypatch):
        tcp_polls = self._endpoint(monkeypatch, explicit=False, alive_polls=2)

        activation.wait_for_daemon_absence()

        # Two polls saw the closing listener still bound; the third proved it gone.
        assert len(tcp_polls) == 3

    def test_a_listener_that_never_releases_the_port_blocks_the_flip(self, monkeypatch):
        self._endpoint(monkeypatch, explicit=False, alive_polls=10_000)

        # The status snapshot reports no daemon, so the refusal names the
        # endpoint that still answers rather than a daemon that "stayed live".
        with pytest.raises(RuntimeError, match=r"127\.0\.0\.1:7424 still accepts connections"):
            activation.wait_for_daemon_absence()

    def test_an_unresolvable_endpoint_is_an_unverified_shutdown(self, monkeypatch):
        from daecore.scripts import mcp_launcher

        def unresolvable():
            raise OSError("no home")

        monkeypatch.setattr(mcp_launcher, "resolve_daemon_endpoint", unresolvable)

        with pytest.raises(RuntimeError, match="could not be verified"):
            activation.wait_for_daemon_absence()

    def test_an_explicit_remote_endpoint_is_not_waited_on(self, monkeypatch):
        tcp_polls = self._endpoint(monkeypatch, explicit=True, alive_polls=10_000)

        activation.wait_for_daemon_absence()

        assert tcp_polls == []


def _make_runtime_dir(name: str) -> Path:
    target = _runtime_root() / name
    scripts = target / _SCRIPTS
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / f"daecore{_EXE_SUFFIX}").write_text("stub")
    (scripts / f"python{_EXE_SUFFIX}").write_text("stub")
    return target


def _cpu_profile():
    return execution_profile.FLOOR_PROFILE


def _write_cpu_record(runtime_target: Path | None):
    return execution_profile.write_activation(
        requested_mode="cpu",
        requested_source="explicit",
        profile=_cpu_profile(),
        runtime_target=str(runtime_target) if runtime_target is not None else None,
        onnx_runtime_version="1.0.0",
        selection_reason="test baseline",
        verification_detail="test baseline record",
    )


def _update_payload(target: Path, version: str) -> dict:
    return daemon_update.update_state_payload(daemon_update.UpdateState(
        source_kind="published", installed_version=version,
        runtime_target=str(target), checked_at=1.0,
    ))


class _Seams:
    """Record the process boundaries exercised by one transaction."""

    def __init__(
        self,
        *,
        daemon_alive: bool = True,
        stop_result: bool | BaseException = True,
        models_rc: int = 0,
        restart_ok: bool | BaseException = True,
        verify_ok: bool = True,
        restore_restart_ok: bool = True,
        restore_verify_ok: bool = True,
        publish_error: BaseException | None = None,
        install: object | None = None,
    ) -> None:
        self.calls: list[tuple] = []
        self._daemon_alive = daemon_alive
        self._stop_result = stop_result
        self._models_rc = models_rc
        self._restart_ok = restart_ok
        self._verify_ok = verify_ok
        self._restore_restart_ok = restore_restart_ok
        self._restore_verify_ok = restore_verify_ok
        self._publish_error = publish_error
        self._install = install
        self._daemon_running = daemon_alive
        self._restarted_exes: list[str] = []

    def build(self) -> activation.ActivationSeams:
        return activation.ActivationSeams(
            install=self._install or self._default_install,
            ensure_provider=lambda plan, python: self.calls.append(
                ("ensure_provider", python)
            ),
            validate_candidate=lambda candidate: self.calls.append(
                ("validate", str(candidate))
            ),
            runtime_version=lambda candidate: (
                candidate.name.removeprefix("daecore-").split("+", 1)[0]
            ),
            prepare_models=self._prepare_models,
            snapshot_alive=lambda: self._daemon_running,
            stop_daemon=self._stop_daemon,
            wait_down=lambda: None,
            publish_relay=self._publish_relay,
            restart_daemon=self._restart_daemon,
            verify_daemon=self._verify_daemon,
        )

    def _default_install(
        self, *, target_version, requirement_version, runtime_root, pip_install,
        validate,
    ) -> InstallOutcome:
        target = runtime_root / f"daecore-{target_version}"
        reused = target.exists()
        if not reused:
            _make_runtime_dir(target.name)
        self.calls.append(("install", target_version, reused))
        validate(target)
        return InstallOutcome(
            status="staged",
            target_dir=target,
            detail="staged",
            reused_existing=reused,
        )

    def _prepare_models(self, candidate_python: str) -> int:
        self.calls.append(("prepare_models", candidate_python))
        return self._models_rc

    def _stop_daemon(self, *, replacement_version=None) -> bool:
        self.calls.append(("stop", replacement_version))
        if isinstance(self._stop_result, BaseException):
            raise self._stop_result
        if self._stop_result and self._daemon_running:
            self._daemon_running = False
            return True
        return False

    def _publish_relay(self, candidate: Path) -> None:
        self.calls.append(("publish_relay", str(candidate)))
        if self._publish_error is not None:
            error, self._publish_error = self._publish_error, None
            raise error

    def _restart_daemon(self, exe: str) -> bool:
        self.calls.append(("restart", exe))
        self._restarted_exes.append(exe)
        first_restart = len(self._restarted_exes) == 1
        ok = self._restart_ok if first_restart else self._restore_restart_ok
        if isinstance(ok, BaseException):
            raise ok
        if ok:
            self._daemon_running = True
        return ok

    def _verify_daemon(self, exe: str, expected_profile) -> bool:
        self.calls.append(("verify", exe, expected_profile))
        verifies = [c for c in self.calls if c[0] == "verify"]
        return self._verify_ok if len(verifies) == 1 else self._restore_verify_ok


def _request(
    *, version: str = "9.9.9", embedding_change: bool = False,
    skip_models: bool = False,
    restart: bool = True,
    predecessor_exe: str | None = None,
) -> activation.UpdateActivationRequest:
    return activation.UpdateActivationRequest(
        target_version=version,
        candidate_version=version.split("+", 1)[0],
        requirement_version=version,
        runtime_root=_runtime_root(),
        profile_id=_cpu_profile().profile_id,
        requested_mode="cpu",
        requested_source="explicit",
        selection_reason="test transition",
        embedding_execution_change=embedding_change,
        served_generation=None,
        skip_models=skip_models,
        restart_daemon=restart,
        predecessor_exe=predecessor_exe,
        new_update_state=_update_payload(
            _runtime_root() / f"daecore-{version}", version.split("+", 1)[0],
        ),
    )


def _run(request, seams: _Seams, **kwargs) -> activation.ActivationOutcome:
    return activation.run_update_transition(request, seams=seams.build(), **kwargs)


def _pointer() -> Path | None:
    return runtime.current_target()

def _marker() -> Path:
    return _runtime_root() / "current.rollback"


def _events() -> list[dict]:
    log = paths.home() / "daemon_events.jsonl"
    if not log.exists():
        return []
    return [
        json.loads(line)
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class TestCommit:
    def test_committed_transition_moves_pair_and_clears_transition_state(self):
        old = _make_runtime_dir("daecore-1.0.0")
        runtime_dir = _runtime_root()
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams()

        outcome = _run(_request(), seams)

        assert outcome.status == "committed"
        assert outcome.daemon_restarted is True
        new = runtime_dir / "daecore-9.9.9"
        assert _pointer() is not None and _pointer().resolve() == new.resolve()
        record = execution_profile.load_state_strict()
        assert record is not None
        assert Path(record.active_runtime["runtime_target"]).resolve() == new.resolve()
        assert record.pending is None
        assert activation.read_transition_journal() is None
        assert not _marker().exists()
        receipt = daemon_update.read_update_state()
        assert receipt is not None and Path(receipt.runtime_target).resolve() == new.resolve()
        assert daemon_update.read_pending_update_state() is None
        assert old.exists()
        kinds = [event["kind"] for event in _events()]
        assert "update.installed" in kinds
        stop_calls = [c for c in seams.calls if c[0] == "stop"]
        assert stop_calls == [("stop", "9.9.9")]
        verify_calls = [c for c in seams.calls if c[0] == "verify"]
        assert verify_calls and verify_calls[0][2] == _cpu_profile().profile_id

    def test_no_restart_commit_rests_on_readback_and_skips_daemon(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams(daemon_alive=False)

        outcome = _run(_request(restart=False), seams)

        assert outcome.status == "committed"
        assert outcome.daemon_restarted is False
        assert not any(c[0] == "restart" for c in seams.calls)
        assert activation.read_transition_journal() is None

    def test_retry_after_failed_verification_reuses_the_staged_candidate(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        first = _Seams(verify_ok=False)
        first_outcome = _run(_request(), first)
        assert first_outcome.status == "failed-restored"
        assert _pointer().resolve() == old.resolve()

        second = _Seams()
        outcome = _run(_request(), second)

        assert outcome.status == "committed"
        install_calls = [c for c in second.calls if c[0] == "install"]
        assert install_calls == [("install", "9.9.9", True)]
        assert outcome.reused_existing is True
        assert _pointer().resolve() == (_runtime_root() / "daecore-9.9.9").resolve()


class TestStagedPending:
    def test_embedding_change_stages_durably_and_moves_nothing(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        old_state = daemon_update.update_state_from_payload(
            _update_payload(old, "1.0.0"),
        )
        daemon_update.write_update_state(old_state)
        seams = _Seams()

        outcome = _run(_request(embedding_change=True), seams)

        assert outcome.status == "staged-pending"
        assert _pointer().resolve() == old.resolve()
        assert activation.read_transition_journal() is None
        record = execution_profile.load_state_strict()
        assert record is not None and record.pending is not None
        assert Path(record.pending["runtime_target"]).name == "daecore-9.9.9"
        pending = daemon_update.read_pending_update_state()
        assert pending is not None and Path(pending.runtime_target).name == "daecore-9.9.9"
        assert daemon_update.read_update_state() == old_state
        assert not any(c[0] == "stop" for c in seams.calls)


class TestStagingFailures:
    def test_candidate_install_error_moves_nothing_and_restores_record(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        baseline = _write_cpu_record(old)

        def _failing_install(**kwargs):
            return InstallOutcome(status="error", detail="pip exploded")

        seams = _Seams(install=_failing_install)
        outcome = _run(_request(), seams)

        assert outcome.status == "failed"
        assert "pip exploded" in outcome.detail
        assert _pointer().resolve() == old.resolve()
        record = execution_profile.load_state_strict()
        assert record is not None and record.pending is None
        assert record.active_profile == baseline.active_profile
        assert activation.read_transition_journal() is None

    def test_model_preparation_failure_refuses_activation(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams(models_rc=1)

        outcome = _run(_request(), seams)

        assert outcome.status == "failed"
        assert "model preparation" in outcome.detail
        assert _pointer().resolve() == old.resolve()
        record = execution_profile.load_state_strict()
        assert record is not None and record.pending is None
        assert not any(c[0] == "stop" for c in seams.calls)

    def test_model_preparation_runs_behind_a_durable_recovery_journal(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams()

        def _inspect_journal(candidate_python: str) -> int:
            journal = activation.read_transition_journal()
            assert journal is not None
            assert journal.status == "activating"
            return 0

        seams._prepare_models = _inspect_journal

        assert _run(_request(), seams).status == "committed"

    def test_model_degradation_exit_four_still_commits(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams(models_rc=4)
        warnings: list[tuple] = []

        outcome = _run(
            _request(), seams,
            notify=lambda kind, label, detail=None: warnings.append(
                (kind, label)
            ),
        )

        assert outcome.status == "committed"
        assert ("warn", "models prepared with degradation") in warnings

    def test_skip_models_never_invokes_preparation(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams()

        outcome = _run(_request(skip_models=True), seams)

        assert outcome.status == "committed"
        assert not any(c[0] == "prepare_models" for c in seams.calls)


class TestStopBoundary:
    def test_downgrade_refusal_aborts_before_any_move(self):
        old = _make_runtime_dir("daecore-2.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams(
            stop_result=activation.DowngradeRefusedError("daemon is newer"),
        )

        outcome = _run(_request(version="1.0.0"), seams)

        assert outcome.status == "refused-downgrade"
        assert _pointer().resolve() == old.resolve()
        assert activation.read_transition_journal() is None
        record = execution_profile.load_state_strict()
        assert record is not None and record.pending is None

    def test_stop_failure_restores_a_predecessor_it_already_stopped(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams()

        def _stopped_then_failed(*, replacement_version=None):
            seams._daemon_running = False
            raise RuntimeError("shutdown acknowledgement was lost")

        seams._stop_daemon = _stopped_then_failed

        outcome = _run(_request(), seams)

        assert outcome.status == "failed"
        assert "acknowledgement was lost" in outcome.detail
        assert _pointer().resolve() == old.resolve()
        assert activation.read_transition_journal() is None
        assert any(call[0] == "restart" for call in seams.calls)


class TestRestoration:
    def test_restart_exception_restores_and_verifies_the_predecessor(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        baseline = _write_cpu_record(old)
        old_state = daemon_update.update_state_from_payload(
            _update_payload(old, "1.0.0"),
        )
        daemon_update.write_update_state(old_state)
        seams = _Seams(restart_ok=RuntimeError("spawn boundary failed"))

        outcome = _run(_request(), seams)

        assert outcome.status == "failed-restored"
        assert _pointer().resolve() == old.resolve()
        record = execution_profile.load_state_strict()
        assert record is not None
        assert record.active_profile == baseline.active_profile
        assert Path(record.active_runtime["runtime_target"]).resolve() == old.resolve()
        assert activation.read_transition_journal() is None
        assert daemon_update.read_update_state() == old_state
        assert not _marker().exists()
        restarts = [c[1] for c in seams.calls if c[0] == "restart"]
        assert len(restarts) == 2
        assert Path(restarts[1]).resolve().is_relative_to(old.resolve())
        assert (_runtime_root() / "daecore-9.9.9").exists()

    def test_failed_restoration_restart_preserves_a_restoring_journal(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams(verify_ok=False, restore_restart_ok=False)

        outcome = _run(_request(), seams)

        assert outcome.status == "restoration-failed"
        journal = activation.read_transition_journal()
        assert journal is not None and journal.status == "restoring"
        # The pair state itself is back; only the service proof is missing.
        assert _pointer().resolve() == old.resolve()

    def test_restoration_crash_reports_truthfully_and_keeps_the_journal(
        self, monkeypatch,
    ):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams(verify_ok=False)
        monkeypatch.setattr(
            "daecore.daemon.runtime.restore_current_target",
            lambda target: (_ for _ in ()).throw(RuntimeError("disk pulled")),
        )

        outcome = _run(_request(), seams)

        assert outcome.status == "restoration-failed"
        assert "disk pulled" in outcome.detail
        journal = activation.read_transition_journal()
        assert journal is not None and journal.status == "restoring"

    def test_interrupt_during_move_restores_and_reraises(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams(publish_error=KeyboardInterrupt())

        with pytest.raises(KeyboardInterrupt):
            _run(_request(), seams)

        assert _pointer().resolve() == old.resolve()
        assert activation.read_transition_journal() is None

    def test_interrupt_during_staging_cleans_the_transient_pending(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        baseline = _write_cpu_record(old)
        seams = _Seams()

        def _interrupted_models(candidate_python: str) -> int:
            raise KeyboardInterrupt()

        seams._prepare_models = _interrupted_models

        with pytest.raises(KeyboardInterrupt):
            _run(_request(), seams)

        assert _pointer().resolve() == old.resolve()
        record = execution_profile.load_state_strict()
        assert record is not None and record.pending is None
        assert record.active_profile == baseline.active_profile
        assert activation.read_transition_journal() is None

    def test_no_restart_failure_restores_the_previously_running_daemon(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams(publish_error=RuntimeError("publication failed"))

        outcome = _run(_request(restart=False), seams)

        assert outcome.status == "failed-restored"
        restarts = [call for call in seams.calls if call[0] == "restart"]
        assert len(restarts) == 1
        assert Path(restarts[0][1]).resolve().is_relative_to(old.resolve())

    def test_failed_activation_emits_no_installed_event(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)

        outcome = _run(_request(), _Seams(verify_ok=False))

        assert outcome.status == "failed-restored"
        assert "update.installed" not in [event["kind"] for event in _events()]


class TestAuthorityRefusals:
    def test_caller_held_installation_lock_spans_activation(self):
        from daecore.daemon.update import acquire_update_lock

        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        held = acquire_update_lock(activation.update_lock_path())
        assert held is not None
        try:
            outcome = _run(
                _request(restart=False), _Seams(daemon_alive=False),
                update_lock=held,
            )
            assert outcome.status == "committed"
            assert held.is_held
            held.release()
            refused = _run(_request(), _Seams(), update_lock=held)
            assert refused.status == "refused-state"
        finally:
            held.release()

    def test_concurrent_transition_is_refused_busy(self):
        from daecore.daemon.update import acquire_update_lock

        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        held = acquire_update_lock(activation.update_lock_path())
        assert held is not None
        try:
            outcome = _run(_request(), _Seams())
        finally:
            held.release()

        assert outcome.status == "refused-busy"
        assert _pointer().resolve() == old.resolve()

    def test_live_owned_journal_refuses_a_new_transition(self):
        """A journal whose owner still holds the update lock is never touched.

        Liveness is the OS-held lock itself: the concurrent-update refusal
        and the live-journal refusal are the same door, so a recycled owner
        pid can neither wedge nor bypass it.
        """
        from daecore.daemon.update import acquire_update_lock

        old = _make_runtime_dir("daecore-1.0.0")
        new = _make_runtime_dir("daecore-9.9.9")
        _write_pointer_for_test(old)
        previous = _write_cpu_record(old)
        new_record = execution_profile.build_activation_record(
            requested_mode="cpu",
            requested_source="explicit",
            profile=_cpu_profile(),
            runtime_target=str(new),
            onnx_runtime_version="1.0.0",
            selection_reason="test",
            verification_detail="test",
        )
        activation.write_transition_journal(activation.TransitionJournal(
            phase="runtime-flip",
            status="activating",
            owner_pid=os.getppid(),
            daemon_was_running=False,
            old_runtime_target=str(old),
            new_runtime_target=str(new),
            new_record=new_record.payload(),
            previous_record=previous.payload(),
        ))
        lock = acquire_update_lock(activation.update_lock_path())
        assert lock is not None
        try:
            outcome = _run(_request(), _Seams())
        finally:
            lock.release()

        assert outcome.status == "refused-busy"
        assert "already in flight" in outcome.detail
        assert activation.read_transition_journal() is not None

    def test_dead_journal_is_recovered_before_the_new_transition(self):
        old = _make_runtime_dir("daecore-1.0.0")
        new = _make_runtime_dir("daecore-9.9.9")
        _write_pointer_for_test(new)
        previous = _write_cpu_record(old)
        new_record = execution_profile.build_activation_record(
            requested_mode="cpu",
            requested_source="explicit",
            profile=_cpu_profile(),
            runtime_target=str(new),
            onnx_runtime_version="1.0.0",
            selection_reason="test",
            verification_detail="test",
        )
        activation.write_transition_journal(activation.TransitionJournal(
            phase="runtime-flip",
            status="activating",
            owner_pid=999_999_999,
            daemon_was_running=False,
            old_runtime_target=str(old),
            new_runtime_target=str(new),
            new_record=new_record.payload(),
            previous_record=previous.payload(),
        ))

        outcome = _run(_request(), _Seams())

        # Recovery restored the predecessor, then the fresh transition
        # re-activated the candidate and committed.
        assert outcome.recovered_at_start == "restored"
        assert outcome.status == "committed"

    def test_foreign_runtime_pointer_refuses_before_staging(self, tmp_path):
        foreign = tmp_path / "outside-runtime"
        foreign.mkdir()
        current = _runtime_root() / "current"
        current.write_text(str(foreign))
        _write_cpu_record(None)

        outcome = _run(_request(), _Seams())

        assert outcome.status == "refused-state"
        assert "outside the managed runtime directory" in outcome.detail

    def test_corrupt_profile_record_refuses_before_staging(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        state_path = paths.home() / "execution-profile.json"
        state_path.write_text("{not json", encoding="utf-8")
        execution_profile.invalidate_cache()

        outcome = _run(_request(), _Seams())

        assert outcome.status == "refused-state"

    def test_self_targeting_pointer_refuses_before_staging(self):
        current = _runtime_root() / "current"
        current.write_text(str(current))
        _write_cpu_record(None)

        outcome = _run(_request(), _Seams())

        assert outcome.status == "refused-state"
        assert "targets itself" in outcome.detail

    def test_missing_pointer_is_a_valid_first_adoption(self):
        _write_cpu_record(None)
        seams = _Seams(daemon_alive=False)

        outcome = _run(_request(restart=False), seams)

        assert outcome.status == "committed"
        assert _pointer().resolve() == (_runtime_root() / "daecore-9.9.9").resolve()

    def test_forward_update_after_a_committed_transition_collects_history(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        first = _run(_request(version="9.9.9"), _Seams())
        assert first.status == "committed"

        second = _run(_request(version="10.0.0"), _Seams())

        assert second.status == "committed"
        assert _pointer().resolve() == (_runtime_root() / "daecore-10.0.0").resolve()
        assert (_runtime_root() / "daecore-9.9.9").exists()
        assert not old.exists()
        assert activation.read_transition_journal() is None
        assert not _marker().exists()

    def test_broken_pointer_target_proceeds_as_repair(self):
        vanished = _runtime_root() / "daecore-0.9.0"
        current = _runtime_root() / "current"
        current.write_text(str(vanished))
        _write_cpu_record(None)
        seams = _Seams(daemon_alive=False)

        outcome = _run(_request(restart=False), seams)

        assert outcome.status == "committed"
        assert _pointer().resolve() == (_runtime_root() / "daecore-9.9.9").resolve()


def _write_pointer_for_test(target: Path) -> None:
    """Seed the runtime pointer directly; tests own their starting state."""
    current = _runtime_root() / "current"
    current.write_text(str(target))


class _FakePointer:
    def __init__(self, path: Path, generation: int = 1) -> None:
        self.path = path
        self.generation = generation


class TestPairSessionAuthorities:
    """The pair session composes with the offline maintenance fence."""

    def _session(self, seams: _Seams) -> activation.PairActivationSession:
        candidate = _make_runtime_dir("daecore-9.9.9")
        previous = execution_profile.load_state_strict()
        assert previous is not None
        pending_state = _update_payload(candidate, "9.9.9")
        daemon_update.write_pending_update_state(
            daemon_update.update_state_from_payload(pending_state),
        )
        plan = activation.PendingCompletionPlan(
            candidate=candidate,
            candidate_version="9.9.9",
            update_state=pending_state,
            profile_id=_cpu_profile().profile_id,
            mode="cpu",
            requested_mode="cpu",
            requested_source="explicit",
            selection_reason="test pair",
            onnx_runtime_version="1.0.0",
            served_generation=None,
        )
        return activation.PairActivationSession(
            plan, previous, seams=seams.build(),
        )

    def _patch_generations(self, monkeypatch, base: Path) -> list:
        committed: list = []
        old_target = base.parent / f"{base.name}.gen-1"
        pointer = [_FakePointer(old_target)]

        monkeypatch.setattr(
            "daecore.storage.index_generations.read_pointer",
            lambda path: pointer[0],
        )

        def _commit(path, target, encryption_key=None):
            committed.append(target)
            pointer[0] = _FakePointer(target, generation=2)
            return pointer[0]

        monkeypatch.setattr(
            "daecore.storage.index_generations.commit_generation", _commit,
        )
        return committed

    def test_activate_under_the_offline_fence_reuses_its_lease(
        self, tmp_path, monkeypatch,
    ):
        from daecore.daemon import lifecycle_gate

        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams(daemon_alive=True)
        base = tmp_path / "index" / "corpus.db"
        base.parent.mkdir(parents=True)
        committed = self._patch_generations(monkeypatch, base)
        monkeypatch.setattr(
            lifecycle_gate,
            "acquire_lifecycle_lease",
            lambda mode, *, operation, **kwargs: lifecycle_gate.LeaseAttempt(
                lease=None,
                decision=lifecycle_gate.MaintenanceDecision(
                    active=True,
                    mode=lifecycle_gate.LifecycleMode.MAINTENANCE,
                    operation="refresh",
                    owner_pid=os.getpid(),
                ),
            ),
        )
        session = self._session(seams)
        session.capture_daemon_state()
        seams._daemon_running = False

        pointer = session.activate(
            base, base.parent / f"{base.name}.gen-2", None,
        )
        seams._daemon_running = True

        assert pointer.generation == 2
        assert committed and committed[0].name.endswith(".gen-2")
        assert session.activated
        assert session.verify_or_rollback(candidate_already_running=True) is True
        assert not any(call[0] == "restart" for call in seams.calls)
        assert activation.read_transition_journal() is None
        state = daemon_update.read_update_state()
        assert state is not None and Path(state.runtime_target) == session.plan.candidate
        assert daemon_update.read_pending_update_state() is None

    def test_activate_refuses_a_foreign_maintenance_owner(
        self, tmp_path, monkeypatch,
    ):
        from daecore.daemon import lifecycle_gate

        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        base = tmp_path / "index" / "corpus.db"
        base.parent.mkdir(parents=True)
        self._patch_generations(monkeypatch, base)
        monkeypatch.setattr(
            lifecycle_gate,
            "acquire_lifecycle_lease",
            lambda mode, *, operation, **kwargs: lifecycle_gate.LeaseAttempt(
                lease=None,
                decision=lifecycle_gate.MaintenanceDecision(
                    active=True,
                    mode=lifecycle_gate.LifecycleMode.MAINTENANCE,
                    operation="uninstall",
                    owner_pid=999_999_999,
                ),
            ),
        )
        session = self._session(_Seams(daemon_alive=False))

        with pytest.raises(RuntimeError, match="lifecycle maintenance is active"):
            session.activate(base, base.parent / f"{base.name}.gen-2", None)

        assert _pointer().resolve() == old.resolve()
        assert activation.read_transition_journal() is None


class TestCommitGuards:
    """Commit-time destructive steps fail closed."""

    @pytest.mark.parametrize("failure", ("pending", "collector"))
    def test_collection_failure_never_rolls_back_a_committed_pair(
        self, monkeypatch, failure,
    ):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)

        def _boom():
            raise RuntimeError("pending state unreadable")

        class _S(_Seams):
            def _publish_relay(self, candidate):
                super()._publish_relay(candidate)
                if failure == "pending":
                    monkeypatch.setattr(execution_profile, "load_state", _boom)
                else:
                    monkeypatch.setattr(activation, "gc_runtimes", _boom)

        seams = _S()
        events: list[tuple] = []

        outcome = _run(
            _request(), seams,
            notify=lambda kind, label, detail=None: events.append(
                (kind, label, detail)
            ),
        )

        assert outcome.status == "committed"
        # The superseded runtime survives: collection was skipped, not run
        # with a partial keep-set.
        assert old.exists()
        assert activation.read_transition_journal() is None
        assert not _marker().exists()
        assert any(
            "collection skipped" in (detail or "")
            for _kind, label, detail in events
            if label == "runtime gc"
        )


class TestReadbackCommitGate:
    """The no-restart commit basis actually gates the commit."""

    def test_lost_record_publication_fails_the_readback_and_restores(
        self, monkeypatch,
    ):
        """If the record write is lost, the moved pair must not commit on
        the pointer alone -- the readback restores the predecessor."""
        from daecore.inference.profile import state as profile_state

        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        monkeypatch.setattr(
            profile_state, "restore_record", lambda record, home=None: None,
        )
        seams = _Seams(daemon_alive=False)

        outcome = _run(_request(restart=False), seams)

        assert outcome.status == "restoration-failed"
        assert "did not read back consistently" in outcome.detail
        assert _pointer() is not None and _pointer().resolve() == old.resolve()
        record = execution_profile.load_state_strict()
        assert record is not None
        assert Path(record.active_runtime["runtime_target"]).resolve() == (
            old.resolve()
        )
        assert record.pending is not None
        assert activation.read_transition_journal().status == "restoring"
        assert (_runtime_root() / "daecore-9.9.9").exists()

    def test_wrong_profile_with_the_candidate_path_fails_readback(self, monkeypatch):
        from daecore.inference.profile import state as profile_state

        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        real_restore = profile_state.restore_record

        def _wrong_profile(record, home=None):
            if Path(str(record.active_runtime.get("runtime_target"))).name == (
                "daecore-9.9.9"
            ):
                record = execution_profile.build_activation_record(
                    requested_mode="auto",
                    requested_source="auto",
                    profile=execution_profile.get_profile("dml.v1"),
                    runtime_target=record.active_runtime["runtime_target"],
                    onnx_runtime_version="1.0.0",
                    selection_reason="wrong profile",
                    verification_detail="wrong profile",
                )
            return real_restore(record, home)

        monkeypatch.setattr(profile_state, "restore_record", _wrong_profile)

        outcome = _run(_request(restart=False), _Seams(daemon_alive=False))

        assert outcome.status == "failed-restored"


class TestMaintenanceRefusal:
    """The lifecycle gate refuses before any staging, and frees the lock."""

    def test_refusal_precedes_staging_and_releases_the_update_lock(
        self, monkeypatch,
    ):
        from daecore.daemon import lifecycle_gate
        from daecore.daemon.update import acquire_update_lock

        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        monkeypatch.setattr(
            lifecycle_gate,
            "acquire_lifecycle_lease",
            lambda mode, *, operation, **kwargs: lifecycle_gate.LeaseAttempt(
                lease=None,
                decision=lifecycle_gate.MaintenanceDecision(
                    active=True,
                    mode=lifecycle_gate.LifecycleMode.MAINTENANCE,
                    operation="store restore",
                    owner_pid=999_999_999,
                ),
            ),
        )
        seams = _Seams()

        outcome = _run(_request(), seams)

        assert outcome.status == "refused-maintenance"
        assert outcome.maintenance_payload is not None
        assert not any(c[0] == "install" for c in seams.calls)
        assert not any(c[0] == "stop" for c in seams.calls)
        lock = acquire_update_lock(activation.update_lock_path())
        assert lock is not None, "the refusal must release the update lock"
        lock.release()


class TestLeaseOrdering:
    """Every predecessor restart happens after the lease is released."""

    def test_restoration_releases_the_lease_before_restarting(
        self, monkeypatch,
    ):
        """A publish failure restores under a still-held lease; the restart
        it issues must not be refused by this transaction's own gate."""
        from daecore.daemon import lifecycle_gate

        events: list[str] = []

        class _Lease:
            def release(self):
                events.append("lease_release")

        monkeypatch.setattr(
            lifecycle_gate,
            "acquire_lifecycle_lease",
            lambda mode, *, operation, **kwargs: lifecycle_gate.LeaseAttempt(
                lease=_Lease(), decision=None,
            ),
        )

        class _S(_Seams):
            def _restart_daemon(self, exe: str) -> bool:
                events.append("restart")
                return super()._restart_daemon(exe)

        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        pre_exe = str(old / _SCRIPTS / f"daecore{_EXE_SUFFIX}")
        seams = _S(publish_error=RuntimeError("relay publication failed"))

        outcome = _run(_request(predecessor_exe=pre_exe), seams)

        assert outcome.status == "failed-restored"
        assert "lease_release" in events and "restart" in events
        assert events.index("lease_release") < events.index("restart")
        assert _pointer() is not None and _pointer().resolve() == old.resolve()


class TestRecoveryStopsServingDaemon:
    """Restoring recovery never moves pointers beneath a live daemon."""

    def test_recovery_stops_the_daemon_before_restoring(self, monkeypatch):
        old = _make_runtime_dir("daecore-1.0.0")
        new = _make_runtime_dir("daecore-9.9.9")
        _write_pointer_for_test(new)
        previous = _write_cpu_record(old)
        new_record = execution_profile.build_activation_record(
            requested_mode="cpu",
            requested_source="explicit",
            profile=_cpu_profile(),
            runtime_target=str(new),
            onnx_runtime_version="1.0.0",
            selection_reason="test",
            verification_detail="test",
        )
        activation.write_transition_journal(activation.TransitionJournal(
            phase="runtime-flip",
            status="activating",
            owner_pid=999_999_999,
            daemon_was_running=True, relay_replacement_started=True,
            old_runtime_target=str(old),
            new_runtime_target=str(new),
            new_record=new_record.payload(),
            previous_record=previous.payload(),
        ))
        order: list[str] = []
        alive = {"value": True}
        monkeypatch.setattr(
            "daecore.daemon.status.build_snapshot",
            lambda: {"alive": alive["value"]},
        )
        monkeypatch.setattr(
            activation, "request_daemon_stop",
            lambda **kwargs: (
                order.append("stop"), alive.__setitem__("value", False), True
            )[-1],
        )
        monkeypatch.setattr(
            activation, "wait_for_daemon_absence",
            lambda: order.append("proven-down"),
        )
        monkeypatch.setattr(
            activation,
            "restart_runtime_daemon",
            lambda _exe: (
                order.append("restart"), alive.__setitem__("value", True), True
            )[-1],
        )
        monkeypatch.setattr(
            activation,
            "verify_activated_daemon",
            lambda _exe, _profile: order.append("verify") or True,
        )

        def _restore(target):
            order.append("restore")
            runtime.restore_current_target(target)

        action = activation.recover_incomplete_transition(
            runtime_restore=_restore, relay_restore=lambda _: order.append("relay"),
        )
        assert action == "restored"
        assert order == ["stop", "proven-down", "restore", "relay", "restart", "verify"]
        assert activation.read_transition_journal() is None


class TestStagingAbandonTruth:
    """A pre-flip abandon returns to the literal pre-transaction state."""

    def test_first_adoption_staging_failure_removes_the_baseline(self):
        """A first-ever transition writes a baseline record during staging;
        abandoning before any flip must remove it again, or "nothing
        authoritative changed" would be false."""
        assert execution_profile.load_state_strict() is None
        seams = _Seams(daemon_alive=False, models_rc=1)

        outcome = _run(_request(restart=False), seams)

        assert outcome.status == "failed"
        assert execution_profile.load_state_strict() is None
        assert execution_profile.load_state().record is None

    def test_downgrade_cleanup_failure_preserves_recovery_evidence(
        self, monkeypatch,
    ):
        from daecore.inference.profile import state as profile_state

        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)

        def _boom(record, home=None):
            raise RuntimeError("record store unavailable")

        monkeypatch.setattr(profile_state, "restore_record", _boom)
        seams = _Seams(
            stop_result=activation.DowngradeRefusedError("daemon is newer"),
        )

        outcome = _run(_request(), seams)

        assert outcome.status == "restoration-failed"
        journal = activation.read_transition_journal()
        assert journal is not None and journal.status == "restoring"
        assert "record store unavailable" in outcome.detail


class TestRestorationVerifyGap:
    """A restored daemon that cannot prove its profile is not a restoration."""

    def test_restored_daemon_failing_verification_is_restoration_failed(self):
        old = _make_runtime_dir("daecore-1.0.0")
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        pre_exe = str(old / _SCRIPTS / f"daecore{_EXE_SUFFIX}")
        seams = _Seams(verify_ok=False, restore_verify_ok=False)

        outcome = _run(_request(predecessor_exe=pre_exe), seams)

        assert outcome.status == "restoration-failed"
        assert any(
            "did not verify its profile state" in note
            for note in outcome.notes
        )
        journal = activation.read_transition_journal()
        assert journal is not None and journal.status == "restoring"


class TestUnreadablePointer:
    """An unreadable pointer refuses the transaction before staging."""

    def test_pointer_that_exists_but_cannot_be_read_refuses(self):
        current = _runtime_root() / "current"
        current.mkdir()
        _write_cpu_record(None)
        seams = _Seams()

        outcome = _run(_request(), seams)

        assert outcome.status == "refused-state"
        assert "cannot be read" in outcome.detail
        assert not any(c[0] == "install" for c in seams.calls)
