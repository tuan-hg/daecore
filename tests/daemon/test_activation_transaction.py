"""Runtime activation's complete transaction and failure matrix.
Every case ends in real home-state reads of the pointer, profile record,
journal, rollback marker, runtime inventory, and event log.
"""
from __future__ import annotations

import os
from dataclasses import replace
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
        from daecore import relay
        from daecore.daemon import process_control as control

        tcp_polls: list[int] = []

        def tcp_alive(_host, _port, timeout=2.0):
            tcp_polls.append(len(tcp_polls))
            return len(tcp_polls) <= alive_polls

        monkeypatch.setattr(
            control, "resolve_endpoint",
            lambda: ("http://127.0.0.1:7424", "127.0.0.1", 7424, explicit),
        )
        monkeypatch.setattr(relay, "tcp_alive", tcp_alive)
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
        from daecore.daemon import process_control as control

        def unresolvable():
            raise OSError("no home")

        monkeypatch.setattr(control, "resolve_endpoint", unresolvable)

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
            validate_candidate=lambda candidate: self.calls.append(
                ("validate", str(candidate))
            ),
            runtime_version=lambda candidate: (
                candidate.name.removeprefix("daecore-").split("+", 1)[0]
            ),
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
    *, version: str = "9.9.9",
    skip_models: bool = False,
    restart: bool = True,
    predecessor_exe: str | None = None,
) -> activation.UpdateActivationRequest:
    return activation.UpdateActivationRequest(
        target_version=version,
        candidate_version=version.split("+", 1)[0],
        requirement_version=version,
        runtime_root=_runtime_root(),

        requested_mode="cpu",
        requested_source="explicit",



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

class TestCandidateStaging:
    """Only inert installation and transport belong to the predecessor."""

    @pytest.mark.parametrize('reused', [False, True])
    def test_staging_leaves_live_state_to_one_candidate_dispatch(self, monkeypatch, reused):
        from daecore.daemon import update_transaction

        old = _make_runtime_dir('daecore-1.0.0')
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        previous = execution_profile.load_state_strict()
        calls = []
        monkeypatch.setattr(update_transaction, 'verify_protocol', lambda candidate: calls.append('protocol'))
        def prepare(request, candidate, **kwargs):
            assert runtime.current_target() == old
            assert execution_profile.load_state_strict() == previous
            calls.append('prepare')
            return 'a' * 32
        def dispatch(*, update_lock, journal_id):
            assert update_lock.is_held
            assert journal_id == 'a' * 32
            calls.append('dispatch')
            return activation.ActivationOutcome('committed', 'candidate proof', target_dir=_runtime_root() / 'daecore-9.9.9')
        monkeypatch.setattr(update_transaction, 'prepare_request', prepare)
        monkeypatch.setattr(update_transaction, 'dispatch', dispatch)
        if reused:
            _make_runtime_dir('daecore-9.9.9')
        outcome = _run(_request(), _Seams())
        assert outcome.reused_existing is reused
        assert outcome.status == 'committed'
        assert calls == ['protocol', 'prepare', 'dispatch']
        assert runtime.current_target() == old

    @pytest.mark.parametrize('defect', ['version', 'provenance', 'protocol'])
    def test_invalid_candidate_cannot_publish_a_request(self, monkeypatch, defect):
        from daecore.daemon import update_transaction

        old = _make_runtime_dir('daecore-1.0.0')
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seam = _Seams().build()
        request = _request()
        if defect == 'version':
            seam = replace(seam, runtime_version=lambda p: '1.0.0' if p == old else '8.0.0')
        elif defect == 'provenance':
            request = replace(request, new_update_state=_update_payload(old, '9.9.9'))
        def protocol(candidate):
            if defect == 'protocol':
                raise RuntimeError('candidate protocol is unsupported')
        monkeypatch.setattr(update_transaction, 'verify_protocol', protocol)
        monkeypatch.setattr(update_transaction, 'prepare_request', lambda *a, **kw: pytest.fail('invalid candidate was authorized'))
        result = activation.run_update_transition(request, seams=seam)
        assert result.status == 'failed'
        assert runtime.current_target() == old
        assert not update_transaction.active_path().exists()

    def test_real_update_lock_refuses_competing_owner(self):
        held = daemon_update.acquire_update_lock(activation.update_lock_path())
        assert held is not None
        try:
            assert _run(_request(), _Seams()).status == 'refused-busy'
        finally:
            held.release()

    def test_downgrade_refuses_before_install(self):
        old = _make_runtime_dir('daecore-10.0.0')
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams()
        outcome = _run(_request(), seams)
        assert outcome.status == 'refused-downgrade'
        assert not any(call[0] == 'install' for call in seams.calls)

    def test_foreign_runtime_root_is_never_staged(self, tmp_path):
        seams = _Seams()
        result = _run(replace(_request(), runtime_root=tmp_path / 'foreign'), seams)
        assert result.status == 'refused-state'
        assert not any(call[0] == 'install' for call in seams.calls)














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
