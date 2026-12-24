"""Update staging: the predecessor installs and checks the candidate, then hands one request to it."""
from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from daecore import paths
from daecore.daemon import activation, runtime, runtime_switch
from daecore.daemon.runtime_install import InstallOutcome
from daecore.daemon.update import ownership as update_ownership
from daecore.daemon.update import state as update_state
from daecore.inference import profile as execution_profile

pytestmark = pytest.mark.usefixtures("_activation_home", "runtime_replacement_authority")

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
    return update_state.update_state_payload(update_state.UpdateState(
        source_kind="published", installed_version=version,
        runtime_target=str(target), checked_at=1.0,
    ))


class _Seams:
    """Record the process boundaries exercised by one staging."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def build(self) -> activation.ActivationSeams:
        return activation.ActivationSeams(
            install=self._install,
            validate_candidate=lambda candidate: self.calls.append(
                ("validate", str(candidate))
            ),
            runtime_version=lambda candidate: (
                candidate.name.removeprefix("daecore-").split("+", 1)[0]
            ),
        )

    def _install(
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


def _request(
    *, version: str = "9.9.9",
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



        restart_daemon=restart,
        predecessor_exe=predecessor_exe,
        new_update_state=_update_payload(
            _runtime_root() / f"daecore-{version}", version.split("+", 1)[0],
        ),
    )


def _run(request, seams: activation.ActivationSeams, **kwargs) -> runtime_switch.ActivationOutcome:
    with _held_update_lock() as lock:
        return activation.run_update_transition(request, seams=seams, update_lock=lock, **kwargs)


@contextmanager
def _held_update_lock():
    lock = update_ownership.acquire_update_lock(update_ownership.update_lock_path())
    assert lock is not None
    try:
        yield lock
    finally:
        lock.release()


class TestCandidateStaging:
    """Only inert installation and transport belong to the predecessor."""

    @pytest.mark.parametrize('reused', [False, True])
    def test_staging_leaves_live_state_to_one_candidate_dispatch(self, monkeypatch, reused):
        from daecore.daemon.update import dispatch as update_dispatch
        from daecore.daemon.update import journal as update_journal

        old = _make_runtime_dir('daecore-1.0.0')
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        previous = execution_profile.load_state_strict()
        calls = []
        monkeypatch.setattr(update_dispatch, 'verify_protocol', lambda candidate: calls.append('protocol'))
        def prepare(request, candidate, **kwargs):
            assert runtime.current_target() == old
            assert execution_profile.load_state_strict() == previous
            calls.append('prepare')
            return 'a' * 32
        def dispatch(*, update_lock, journal_id):
            assert update_lock.is_held
            assert journal_id == 'a' * 32
            calls.append('dispatch')
            return runtime_switch.ActivationOutcome('committed', 'candidate proof', target_dir=_runtime_root() / 'daecore-9.9.9')
        monkeypatch.setattr(update_journal, 'prepare_request', prepare)
        monkeypatch.setattr(update_dispatch, 'dispatch', dispatch)
        if reused:
            _make_runtime_dir('daecore-9.9.9')
        seams = _Seams()
        assert _run(_request(), seams.build()).status == 'committed'
        assert ('install', '9.9.9', reused) in seams.calls
        assert calls == ['protocol', 'prepare', 'dispatch']
        assert runtime.current_target() == old

    @pytest.mark.parametrize('candidate', ['fresh', 'reused', 'current'])
    def test_a_declined_candidate_is_removed_before_any_update_begins(self, monkeypatch, candidate):
        # Setup's GPU timing may decline the runtime it staged: no update record, and nothing live moves.
        from daecore.daemon.update import dispatch as update_dispatch
        from daecore.daemon.update import journal as update_journal

        old = _make_runtime_dir('daecore-1.0.0')
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        monkeypatch.setattr(update_dispatch, 'verify_protocol', lambda _candidate: None)
        monkeypatch.setattr(update_journal, 'prepare_request',
                            lambda *a, **kw: pytest.fail('a declined candidate began an update'))
        seams = _Seams()
        staged = _runtime_root() / 'daecore-9.9.9'
        if candidate != 'fresh':
            # Staging enrolls each runtime it builds, which is what lets the retirement owner remove one.
            runtime.enroll_runtime(_make_runtime_dir(staged.name))
        if candidate == 'current':
            # Staging never offers the live runtime as a candidate; the removal still refuses it.
            _write_pointer_for_test(staged)
        install = seams._install

        def enrolled(**kwargs):
            outcome = install(**kwargs)
            runtime.enroll_runtime(outcome.target_dir)
            return outcome

        seams._install = enrolled
        checked = []

        def decline(staged):
            checked.append(staged)
            raise activation.CandidateDeclined('the GPU was not clearly faster than the CPU')

        notices = []
        outcome = _run(replace(_request(), before_journal=decline), seams.build(),
                       notify=lambda *notice: notices.append(notice))
        assert (outcome.status, outcome.detail) == ('declined', 'the GPU was not clearly faster than the CPU')
        assert checked == [staged]
        assert staged.exists() is (candidate == 'current')
        assert old.exists() and not update_journal.active_path().exists()
        assert [notice for notice in notices if notice[0] == 'warn'] == []

    def test_a_declined_candidate_still_in_use_is_named_for_later_removal(self, monkeypatch):
        from daecore.daemon import runtime_retirement
        from daecore.daemon.update import dispatch as update_dispatch

        old = _make_runtime_dir('daecore-1.0.0')
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        monkeypatch.setattr(update_dispatch, 'verify_protocol', lambda _candidate: None)
        # The retirement owner keeps a runtime it cannot prove unused.
        monkeypatch.setattr(runtime_retirement, 'retire_candidate_runtime', lambda _path: False)

        def decline(_staged):
            raise activation.CandidateDeclined('the GPU was not clearly faster than the CPU')

        notices = []
        outcome = _run(replace(_request(), before_journal=decline), _Seams().build(),
                       notify=lambda *notice: notices.append(notice))
        assert outcome.status == 'declined'
        assert ('warn', 'The timed runtime could not be removed yet',
                str(_runtime_root() / 'daecore-9.9.9')) in notices

    @pytest.mark.parametrize('defect', ['version', 'provenance', 'protocol'])
    def test_invalid_candidate_cannot_publish_a_request(self, monkeypatch, defect):
        from daecore.daemon.update import dispatch as update_dispatch
        from daecore.daemon.update import journal as update_journal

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
        monkeypatch.setattr(update_dispatch, 'verify_protocol', protocol)
        monkeypatch.setattr(update_journal, 'prepare_request', lambda *a, **kw: pytest.fail('invalid candidate was authorized'))
        result = _run(request, seam)
        assert result.status == 'failed'
        assert runtime.current_target() == old
        assert not update_journal.active_path().exists()

    def test_only_the_held_update_lock_lets_a_transition_begin(self):
        seams = _Seams()
        with _held_update_lock() as lock:
            pass
        outcome = activation.run_update_transition(_request(), update_lock=lock, seams=seams.build())
        assert (outcome.status, outcome.detail) == ('refused-state', 'the supplied update lock is not held')
        assert seams.calls == []

    def test_downgrade_refuses_before_install(self):
        old = _make_runtime_dir('daecore-10.0.0')
        _write_pointer_for_test(old)
        _write_cpu_record(old)
        seams = _Seams()
        outcome = _run(_request(), seams.build())
        assert outcome.status == 'refused-downgrade'
        assert not any(call[0] == 'install' for call in seams.calls)

    def test_foreign_runtime_root_is_never_staged(self, tmp_path):
        seams = _Seams()
        result = _run(replace(_request(), runtime_root=tmp_path / 'foreign'), seams.build())
        assert result.status == 'refused-state'
        assert not any(call[0] == 'install' for call in seams.calls)


def _write_pointer_for_test(target: Path) -> None:
    """Seed the runtime pointer directly; tests own their starting state."""
    current = _runtime_root() / "current"
    current.write_text(str(target))


@pytest.mark.parametrize('kind', ['text', 'symlink'])
@pytest.mark.parametrize('state', ['current', 'missing', 'self', 'foreign'])
def test_runtime_pointer_classification_preserves_valid_links(kind, state, tmp_path, monkeypatch):
    from daecore.daemon.update import dispatch as update_dispatch
    from daecore.daemon.update import journal as update_journal

    root = _runtime_root()
    pointer = root / 'current'
    target = (pointer if state == 'self' else tmp_path / 'foreign'
              if state == 'foreign' else root / 'daecore-1.0.0')
    if state == 'current':
        target.mkdir()
    if kind == 'text':
        pointer.write_text(str(target), encoding='utf-8')
    else:
        try:
            pointer.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            if os.name == 'nt' and getattr(exc, 'winerror', None) == 1314:
                pytest.skip('this Windows account lacks symbolic-link permission; macOS runs this case')
            raise
    monkeypatch.setattr(update_dispatch, 'verify_protocol', lambda candidate: None)
    monkeypatch.setattr(update_journal, 'prepare_request', lambda *a, **k: 'a' * 32)
    monkeypatch.setattr(update_dispatch, 'dispatch', lambda **k:
                        runtime_switch.ActivationOutcome('committed', 'candidate proof', target_dir=root / 'daecore-9.9.9'))
    seams = _Seams()
    result = _run(_request(), seams.build())
    if state in ('current', 'missing'):
        assert result.status == 'committed'
        assert any(call[0] == 'install' for call in seams.calls)
    else:
        assert result.status == 'refused-state'
        assert not seams.calls


@pytest.mark.skipif(os.name != 'nt', reason='extended-length spellings exist only on Windows')
def test_an_extended_length_spelling_of_the_current_runtime_is_not_foreign(monkeypatch):
    from daecore.daemon.update import dispatch as update_dispatch
    from daecore.daemon.update import journal as update_journal

    root = _runtime_root()
    target = root / 'daecore-1.0.0'
    target.mkdir()
    # A Windows symbolic link reads back in this spelling.
    (root / 'current').write_text('\\\\?\\' + str(target.resolve()), encoding='utf-8')
    monkeypatch.setattr(update_dispatch, 'verify_protocol', lambda candidate: None)
    monkeypatch.setattr(update_journal, 'prepare_request', lambda *a, **k: 'a' * 32)
    monkeypatch.setattr(update_dispatch, 'dispatch', lambda **k:
                        runtime_switch.ActivationOutcome('committed', 'candidate proof', target_dir=root / 'daecore-9.9.9'))
    seams = _Seams()
    assert _run(_request(), seams.build()).status == 'committed'
    assert any(call[0] == 'install' for call in seams.calls)
