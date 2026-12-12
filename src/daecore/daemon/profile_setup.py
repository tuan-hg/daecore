"""Configure acceleration through the existing verified runtime transaction."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from daecore import term
from daecore.daemon import activation, runtime, runtime_change, runtime_install
from daecore.daemon.runtime.packages import capture_packages
from daecore.daemon.update import dispatch as update_dispatch
from daecore.daemon.update import ownership as update_ownership
from daecore.daemon.update import state as update_state
from daecore.runtime_contracts import ACCELERATOR_RECHECK_COMMAND


def configure_accelerator(mode: str, *, expected_profile: str | None = None,
                          requested_source: str = 'explicit') -> int:
    """Keep installed package bytes while changing the supported execution profile."""
    lock = update_ownership.acquire_update_lock(update_ownership.update_lock_path())
    if lock is None:
        term.step('fail', 'Another runtime change is running', stream=sys.stderr)
        return 1
    from daecore.inference.accelerator import runtime_install_plan

    try:
        title = f'Switching acceleration to {runtime_install_plan(mode).label}'
    except ValueError:
        title = 'Choosing acceleration for this device'
    try:
        with term.lifecycle(title, stream=sys.stdout, verdicts={'failed': 'Acceleration change did not finish'}) as flow:
            try:
                return _configure(mode, lock, flow, expected_profile=expected_profile,
                                  requested_source=requested_source)
            except (OSError, ValueError, RuntimeError) as exc:
                # The cause is told once, on its row; it can follow a committed switch, so the verdict claims
                # nothing about what stayed.
                term.step('fail', 'Acceleration change stopped', detail=str(exc), stream=sys.stderr)
                flow.finish('failed')
                return 1
    finally:
        lock.release()


def _configure(mode, lock, flow, *, expected_profile=None, requested_source='explicit', declined=None):
    """Change the runtime to ``mode``'s profile; ``declined`` is the GPU timing that sent ``auto`` to the CPU."""
    from daecore.enablement import sentinel_state
    from daecore.inference import profile
    from daecore.inference.accelerator import runtime_install_plan, verify_runtime_provider
    from daecore.package_install import runtime_executable

    blocked = update_dispatch.unresolved_recovery(lock)
    if blocked is not None:
        raise RuntimeError(f'earlier runtime change still requires recovery: {blocked}')
    hardware = profile.probe_hardware()
    if mode == 'auto' and requested_source == 'explicit' and declined is None:
        # `daecore setup --accelerator auto` times the GPU again, apart from one its driver refused: only a
        # new adapter, driver or runtime tries that again.
        check = profile.load_speed_check()
        timed_profile = None if check is None else profile.get_profile(check.profile)
        if (check is not None and check.outcome == 'refused' and not check.stale and timed_profile is not None
                and check.describes(timed_profile, hardware)):
            term.step('warn', 'Kept the CPU', detail=f'{check.reason}; update the GPU driver to try it again',
                      stream=sys.stdout)
        else:
            profile.mark_speed_check_stale()
    resolution = profile.resolve_requested(mode, hardware)
    if declined is not None and resolution.profile.mode != 'cpu':
        raise RuntimeError(f'the GPU timing result could not be read back; run `{ACCELERATOR_RECHECK_COMMAND}`')
    if expected_profile is not None and resolution.profile.profile_id != expected_profile:
        raise RuntimeError('the available profile changed after approval; review installation again')
    current = runtime.current_target()
    predecessor = current or Path(sys.prefix)
    pre_python = str(runtime_executable(predecessor, 'python'))
    timing = None
    if resolution.needs_timing:
        gpu = resolution.profile
        timing = GpuTiming(gpu, hardware)
        if current is not None and verify_runtime_provider(runtime_install_plan(gpu.mode), python_executable=pre_python)[0]:
            # The GPU runtime is installed where Daecore runs: time it there.
            check = timing.measure(pre_python, flow)
            if check.kept == 'cpu':
                return _configure(mode, lock, flow, expected_profile=profile.FLOOR_PROFILE.profile_id,
                                  requested_source=requested_source, declined=check)
            resolution = profile.resolve_requested(mode, hardware)
            timing = None
    state = profile.load_state_strict()
    if (current is not None and state is not None and state.active_profile == resolution.profile.profile_id
            and not resolution.needs_timing
            and state.requested_mode == mode and state.requested_source == requested_source
            and state.pending is None
            and state.acceleration_unfinished is None
            and state.verification.get('result') == 'pass'
            and profile.effective_suspect(profile.active_profile()) is None
            and verify_runtime_provider(runtime_install_plan(resolution.profile.mode), python_executable=pre_python)[0]):
        runtime.publish_seed_launcher(current)
        intent_error = runtime_change.reconcile_assurance_intents(source='setup')
        if intent_error is not None:
            raise RuntimeError(f'acceleration health registration failed: {intent_error}')
        flow.finish('complete', title='No change needed',
                    detail=f'{resolution.profile.label} is already configured and verified')
        return 0

    flow.stage('preflight', 'Verifying the installed package', detail='the Daecore release will stay the same')
    with same_release_request(
        predecessor, current, resolution.profile.mode, mode, requested_source, timing, flow,
        restart_daemon=sentinel_state(scope='user') == 'enabled',
    ) as request:
        flow.stage('apply', f'Preparing {resolution.profile.label}', detail=f'keeping Daecore {request.candidate_version}')

        def notify(kind, label, detail=None):
            if kind == 'stage':
                flow.stage('apply', label, detail=detail)
            else:
                term.step('warn' if kind == 'warn' else 'info', label, detail=detail, stream=sys.stdout)

        outcome = activation.run_update_transition(request, update_lock=lock, notify=notify)
    if outcome.status == 'declined':
        # Its runtime is gone and no update began; the CPU's runtime is next.
        return _configure(mode, lock, flow, expected_profile=profile.FLOOR_PROFILE.profile_id,
                          requested_source=requested_source, declined=timing.result)
    if outcome.status != 'committed':
        term.step('fail', 'The runtime change failed', detail=outcome.detail, stream=sys.stderr)
        term.fix_hint(f'daecore setup --accelerator {mode}', stream=sys.stderr)
        flow.finish('failed', detail='previous runtime restored' if outcome.status == 'failed-restored'
                    else 'the recovery result above describes what remains')
        return 1
    next_state = update_state.update_state_from_payload(request.new_update_state)
    selected = (
        'runtime' if outcome.target_dir is None
        else runtime_change.RuntimeSelection(runtime=outcome.target_dir, receipt=next_state).mismatch()
    )
    if selected == 'runtime':
        raise RuntimeError('the configured runtime did not become current')
    if selected == 'receipt':
        raise RuntimeError('the configured runtime receipt did not verify')
    runtime.publish_seed_launcher(outcome.target_dir)
    intent_error = runtime_change.reconcile_assurance_intents(source='setup')
    if intent_error is not None:
        raise RuntimeError(f'acceleration is active, but its health registration failed: {intent_error}')
    flow.finish('complete', title='Acceleration changed',
                detail=f'{resolution.profile.label} configured; Daecore {request.candidate_version} kept')
    return 0


@contextmanager
def same_release_request(predecessor, current, target_mode, mode, requested_source, timing, flow, *, restart_daemon):
    """Keep this installation's exact packages and source receipt for a change of provider alone."""
    from daecore import package_build
    from daecore.operation_files import WorkArea
    from daecore.package_install import install_runtime, runtime_executable
    from daecore.paths import home

    with WorkArea(home()).allocate('profile-packages', reason='acceleration configuration finished') as work:
        work.payload.mkdir(mode=0o700)
        snapshot = capture_packages(predecessor, work.payload)
        prior = update_state.read_update_state()
        if prior is not None and (Path(prior.runtime_target).resolve() != predecessor.resolve()
                                  or prior.installed_version != snapshot.version):
            raise RuntimeError('the installed package and runtime receipt disagree; run daecore doctor')
        if prior is None:
            origin = snapshot.origins['daecore']
            prior = update_state.UpdateState(
                source_kind='artifact' if origin is not None else 'published',
                source_path=json.loads(origin)['url'] if origin is not None else None,
                source_hash=hashlib.sha256(origin).hexdigest() if origin is not None else None,
                installed_version=snapshot.version,
                runtime_target=str(predecessor),
            )
        root = runtime_install.default_runtime_root()
        name, _notes = runtime_change.flavored_candidate(
            snapshot.version, target_mode, current_runtime=current,
        )
        core_identity = package_build.installed_core_identity(predecessor)

        def install(candidate, _version):
            install_runtime(str(runtime_executable(candidate, 'python')), wheels=snapshot.wheels)
            snapshot.verify_and_restore_origins(candidate)
            if core_identity is not None:
                package_build.record_core_identity(candidate, core_identity)

        next_state = replace(prior, runtime_target=str(root / f'daecore-{name}'), checked_at=time.time())
        yield activation.UpdateActivationRequest(
            target_version=name, candidate_version=snapshot.version, requirement_version=snapshot.version,
            runtime_root=root, requested_mode=mode, requested_source=requested_source,
            restart_daemon=restart_daemon,
            predecessor_exe=str(runtime_executable(predecessor, 'daecore')),
            new_update_state=update_state.update_state_payload(next_state),
            pip_install=install, explicit_accelerator=True, wheels=snapshot.wheels,
            before_journal=timing.candidate_check(flow) if timing else None,
        )


class GpuTiming:
    """One automatic comparison on a verified current runtime or a disposable GPU candidate."""

    def __init__(self, gpu, hardware, *, optional=False, cached=None):
        from daecore.inference import profile

        self.gpu = gpu
        self.hardware = hardware
        self.optional = optional
        self.cached = cached
        self.result = None
        self.selected_mode = None
        serving = profile.load_state_strict()
        self.retained_mode = 'cpu'
        if serving is not None and serving.active_profile == gpu.profile_id:
            self.retained_mode = gpu.mode
        elif optional and serving is not None and serving.mode in profile.supported_modes(hardware):
            # A different GPU backend can still work on the replacement adapter.
            self.retained_mode = serving.mode

    def candidate_check(self, flow):
        """A CPU result retires only the trial runtime, before the first update record."""
        from daecore.package_install import runtime_executable

        def check(candidate):
            result = self.measure(str(runtime_executable(candidate, 'python')), flow, install=True)
            if self.selected_mode != self.gpu.mode:
                raise activation.CandidateDeclined(result.reason)

        return check

    def measure(self, python: str, flow, *, install: bool = False):
        from httpx import TransportError

        from daecore._exclusive_lock import lock_fault
        from daecore.package_install import PackageDownloadError

        # A transport interruption can leave a verified route serving. Rejected
        # packages or models must fail before we can cache a timing decision.
        try:
            check = _time_gpu(self, python, flow, install=install)
        except (ConnectionError, TimeoutError, PackageDownloadError, TransportError) as exc:
            if not self.optional or lock_fault(exc) is not None:
                raise
            return self.unavailable(term.reason(exc))
        return self._settle(check)

    @property
    def unstable_keeps(self):
        return 'cpu' if self.retained_mode == 'cpu' else 'gpu'

    def unavailable(self, cause):
        """A failed optional download proves nothing about the driver. The retained route still needs proof."""
        from daecore.inference import speed_check

        return self._settle(speed_check.incomplete(self.gpu, self.hardware, self.unstable_keeps, cause))

    def _settle(self, check):
        from daecore.inference import profile

        if check is not self.cached:
            profile.write_speed_check(check)
        if profile.load_speed_check() != check or not check.describes(self.gpu, profile.probe_hardware()):
            raise RuntimeError(f'the GPU timing result could not be read back for this device; '
                               f'run `{ACCELERATOR_RECHECK_COMMAND}`')
        self.result = check
        self.selected_mode = self.retained_mode if check.outcome == 'unstable' else (
            'cpu' if check.kept == 'cpu' else self.gpu.mode)
        if check is not self.cached:
            _show_timing(check)
        return check


def _time_gpu(trial, python: str, flow, *, install: bool):
    """Time ``gpu`` against the CPU in ``python``'s runtime.

    ``install`` first installs and proves the GPU runtime in a staged candidate; a device or driver
    that refuses it keeps the CPU without timing.
    """
    from daecore.inference import speed_check
    from daecore.inference.accelerator import (
        ProviderRefused,
        ensure_runtime_provider,
        runtime_install_plan,
    )

    gpu, hardware = trial.gpu, trial.hardware
    if install:
        try:
            ensure_runtime_provider(runtime_install_plan(gpu.mode), python_executable=python)
        except ProviderRefused as refused:
            return speed_check.refused(gpu, hardware, refused.cause)
    if trial.cached is not None:
        return trial.cached
    flow.stage('apply', 'Timing the GPU against the CPU', detail='searches decide; at most a few minutes')
    return speed_check.time_device(gpu, hardware, python=python, unstable_keeps=trial.unstable_keeps)


def _show_timing(check):
    route = 'the GPU' if check.kept == 'gpu' else 'the CPU'
    if check.outcome in ('refused', 'unstable'):
        detail = f'{check.reason}. Update the GPU driver, then check again' if check.outcome == 'refused' else check.reason
        term.step('warn', f'Kept {route}', detail=detail, fix=ACCELERATOR_RECHECK_COMMAND, stream=sys.stdout)
    else:
        # Which device serves, and why, outlasts this run's progress rows.
        term.step('info', f'Kept {route}', detail=check.reason, persistent=True, stream=sys.stdout)
