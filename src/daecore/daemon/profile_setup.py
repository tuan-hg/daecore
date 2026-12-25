"""Configure acceleration through the existing verified runtime transaction."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

from daecore import term
from daecore.daemon import activation, runtime, runtime_change, runtime_install
from daecore.daemon.runtime.packages import capture_packages
from daecore.daemon.update import dispatch as update_dispatch
from daecore.daemon.update import ownership as update_ownership
from daecore.daemon.update import state as update_state
from daecore.runtime_contracts import ACCELERATOR_RECHECK_COMMAND


def configure_accelerator(mode: str) -> int:
    """``daecore setup --accelerator``: a change of device on a screen of its own."""
    from daecore.inference.accelerator import runtime_install_plan

    try:
        title = f'Switching acceleration to {runtime_install_plan(mode).label}'
    except ValueError:
        title = 'Choosing acceleration for this device'
    with term.lifecycle(title, stream=sys.stdout) as flow:
        try:
            done, detail = change_device(mode, flow)
        except (OSError, ValueError, RuntimeError) as exc:
            # The cause is told once, on its row. It can follow a committed switch, so the verdict claims nothing
            # about what stayed unless the change itself says so.
            term.step('fail', 'Acceleration change stopped', detail=term.reason(exc), fix=getattr(exc, 'fix', None),
                      stream=sys.stderr)
            flow.finish('failed', title='Acceleration change did not finish', detail=getattr(exc, 'remains', None))
            return 1
        flow.finish('complete', title=done, detail=detail)
        return 0


class DeviceChangeFailed(RuntimeError):
    """The switch to another device did not commit. ``remains`` says what the installation is left with."""

    def __init__(self, problem: str, *, remains: str, fix: str) -> None:
        super().__init__(problem)
        self.remains, self.fix = remains, fix


def change_device(mode: str, flow, *, expected_profile: str | None = None,
                  requested_source: str = 'explicit') -> tuple[str, str]:
    """Keep installed package bytes while changing the supported execution profile, and return what was done, in a
    few words and in a sentence. ``flow`` shows each step. A change that does not finish raises its cause."""
    lock = update_ownership.acquire_update_lock(update_ownership.update_lock_path())
    if lock is None:
        raise RuntimeError('another change of this installation is running')
    try:
        return _DeviceChange(mode, lock, flow, requested_source).run(expected_profile=expected_profile)
    finally:
        lock.release()


class _DeviceChange:
    """One change of the device that runs the models: what to switch to, whether that is needed, and the switch."""

    def __init__(self, mode, lock, flow, requested_source) -> None:
        self.mode, self.lock, self.flow = mode, lock, flow
        self.requested_source = requested_source

    def run(self, *, expected_profile=None, declined=None) -> tuple[str, str]:
        """Change the runtime to the mode's profile. ``declined`` is the GPU timing that sent ``auto`` to the CPU."""
        from daecore.inference import profile
        from daecore.package_install import runtime_executable

        blocked = update_dispatch.unresolved_recovery(self.lock)
        if blocked is not None:
            raise RuntimeError(f'earlier runtime change still requires recovery: {blocked}')
        hardware = profile.probe_hardware()
        if (self.mode, self.requested_source, declined) == ('auto', 'explicit', None):
            _time_the_gpu_again(hardware)
        resolution = self._resolve(hardware, expected_profile, declined)
        current = runtime.current_target()
        timing = GpuTiming(resolution.profile, hardware) if resolution.needs_timing else None
        if current is None:
            return self._switch(resolution, current, timing)
        python = str(runtime_executable(current, 'python'))
        if timing is not None and _provides(timing.gpu.mode, python):
            # The GPU runtime is installed where Daecore runs: time it there.
            check = timing.measure(python, self.flow)
            if check.kept == 'cpu':
                return self._keep_the_cpu(check)
            resolution, timing = profile.resolve_requested(self.mode, hardware), None
        if self._serves_already(resolution, python):
            return self._confirm(resolution, current)
        return self._switch(resolution, current, timing)

    def _resolve(self, hardware, expected_profile, declined):
        from daecore.inference import profile

        resolution = profile.resolve_requested(self.mode, hardware)
        if declined is not None and resolution.profile.mode != 'cpu':
            raise RuntimeError(f'the GPU timing result could not be read back; run `{ACCELERATOR_RECHECK_COMMAND}`')
        if expected_profile not in (None, resolution.profile.profile_id):
            raise RuntimeError('the available profile changed after approval; review installation again')
        return resolution

    def _keep_the_cpu(self, check) -> tuple[str, str]:
        from daecore.inference import profile

        return self.run(expected_profile=profile.FLOOR_PROFILE.profile_id, declined=check)

    def _serves_already(self, resolution, python: str) -> bool:
        from daecore.inference import profile

        state = profile.load_state_strict()
        if state is None or resolution.needs_timing:
            return False
        recorded = (state.active_profile, state.requested_mode, state.requested_source, state.pending,
                    state.acceleration_unfinished, state.verification.get('result'))
        if recorded != (resolution.profile.profile_id, self.mode, self.requested_source, None, None, 'pass'):
            return False
        return profile.active_profile().suspect is None and _provides(resolution.profile.mode, python)

    def _confirm(self, resolution, current) -> tuple[str, str]:
        runtime.publish_seed_launcher(current)
        _register_health('acceleration health registration failed')
        return 'No change needed', f'{resolution.profile.label} is already configured and verified'

    def _switch(self, resolution, current, timing) -> tuple[str, str]:
        from daecore.enablement import sentinel_state

        device = 'the CPU' if resolution.profile.mode == 'cpu' else 'the GPU'
        steps = {'install': f'Preparing Daecore for {device}', 'switch': f'Switching to {device}'}

        def notify(kind, label, detail=None) -> None:
            if kind in steps:
                self.flow.stage('apply', steps[kind])
            else:
                term.step(kind, label, detail=detail, stream=sys.stdout)

        self.flow.stage('preflight', 'Checking the installed package')
        with same_release_request(
            current, DeviceChoice(resolution.profile.mode, self.mode, self.requested_source),
            restart_daemon=sentinel_state(scope='user') == 'enabled',
            before_journal=timing.candidate_check(self.flow) if timing else None,
        ) as request:
            outcome = activation.run_update_transition(request, update_lock=self.lock, notify=notify)
        if outcome.status == 'declined':
            # Its runtime is gone and no update began; the CPU's runtime is next.
            return self._keep_the_cpu(timing.result)
        if outcome.status != 'committed':
            raise DeviceChangeFailed(outcome.detail, fix=f'daecore setup --accelerator {self.mode}',
                                     remains='the previous runtime is back' if outcome.status == 'failed-restored'
                                     else 'the recovery result above describes what remains')
        _verify_selected(outcome, update_state.update_state_from_payload(request.new_update_state))
        runtime.publish_seed_launcher(outcome.target_dir)
        _register_health('acceleration is active, but its health registration failed')
        return 'Acceleration changed', f'{resolution.profile.label} configured; Daecore {request.candidate_version} kept'


def _provides(mode: str, python: str) -> bool:
    """Whether the runtime of ``python`` already holds what ``mode`` runs on."""
    from daecore.inference.accelerator import runtime_install_plan, verify_runtime_provider

    return verify_runtime_provider(runtime_install_plan(mode), python_executable=python)[0]


def _time_the_gpu_again(hardware) -> None:
    """`daecore setup --accelerator auto` times the GPU again, apart from one its driver refused: only a
    new adapter, driver or runtime tries that again."""
    from daecore.inference import profile

    check = profile.load_speed_check()
    timed = None if check is None else profile.get_profile(check.profile)
    refused = timed is not None and (check.outcome, check.stale) == ('refused', False)
    if refused and check.describes(timed, hardware):
        term.step('warn', 'Kept the CPU', detail=f'{check.reason}; update the GPU driver to try it again',
                  stream=sys.stdout)
    else:
        profile.mark_speed_check_stale()


def _verify_selected(outcome, next_state) -> None:
    selected = (
        'runtime' if outcome.target_dir is None
        else runtime_change.RuntimeSelection(runtime=outcome.target_dir, receipt=next_state).mismatch()
    )
    if selected == 'runtime':
        raise RuntimeError('the configured runtime did not become current')
    if selected == 'receipt':
        raise RuntimeError('the configured runtime receipt did not verify')


def _register_health(problem: str) -> None:
    error = runtime_change.reconcile_assurance_intents(source='setup')
    if error is not None:
        raise RuntimeError(f'{problem}: {error}')


class DeviceChoice(NamedTuple):
    """The device a runtime is built for, and the request that led to it."""

    mode: str
    requested_mode: str
    requested_source: str


def _installed_receipt(predecessor: Path, snapshot):
    """Where the installed package came from: its receipt, or what the package itself says without one."""
    prior = update_state.read_update_state()
    if prior is None:
        origin = snapshot.origins['daecore']
        return update_state.UpdateState(
            source_kind='artifact' if origin is not None else 'published',
            source_path=json.loads(origin)['url'] if origin is not None else None,
            source_hash=hashlib.sha256(origin).hexdigest() if origin is not None else None,
            installed_version=snapshot.version,
            runtime_target=str(predecessor),
        )
    if (Path(prior.runtime_target).resolve(), prior.installed_version) != (predecessor.resolve(), snapshot.version):
        raise RuntimeError('the installed package and runtime receipt disagree; run daecore doctor')
    return prior


@contextmanager
def same_release_request(current: Path | None, device: DeviceChoice, *, restart_daemon: bool, before_journal):
    """Keep this installation's exact packages and source receipt for a change of provider alone."""
    from daecore import package_build
    from daecore.operation_files.work_area import WorkArea
    from daecore.package_install import install_runtime, runtime_executable
    from daecore.paths import home

    predecessor = current or Path(sys.prefix)
    with WorkArea(home()).allocate('profile-packages', reason='acceleration configuration finished') as work:
        work.payload.mkdir(mode=0o700)
        snapshot = capture_packages(predecessor, work.payload)
        prior = _installed_receipt(predecessor, snapshot)
        root = runtime_install.default_runtime_root()
        name, _notes = runtime_change.flavored_candidate(snapshot.version, device.mode, current_runtime=current)
        core_identity = package_build.installed_core_identity(predecessor)

        def install(candidate, _version):
            install_runtime(str(runtime_executable(candidate, 'python')), wheels=snapshot.wheels)
            snapshot.verify_and_restore_origins(candidate)
            if core_identity is not None:
                package_build.record_core_identity(candidate, core_identity)

        next_state = replace(prior, runtime_target=str(root / f'daecore-{name}'), checked_at=time.time())
        yield activation.UpdateActivationRequest(
            target_version=name, candidate_version=snapshot.version, requirement_version=snapshot.version,
            runtime_root=root, requested_mode=device.requested_mode, requested_source=device.requested_source,
            restart_daemon=restart_daemon,
            predecessor_exe=str(runtime_executable(predecessor, 'daecore')),
            new_update_state=update_state.update_state_payload(next_state),
            pip_install=install, explicit_accelerator=True, wheels=snapshot.wheels,
            before_journal=before_journal,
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
        self.retained_mode = self._retained(profile.load_state_strict())

    def _retained(self, serving) -> str:
        """The mode that goes on serving when the comparison decides nothing."""
        from daecore.inference import profile

        if serving is None:
            return 'cpu'
        if serving.active_profile == self.gpu.profile_id:
            return self.gpu.mode
        # A different GPU backend can still work on the replacement adapter.
        still_works = self.optional and serving.mode in profile.supported_modes(self.hardware)
        return serving.mode if still_works else 'cpu'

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
        from daecore.package_install import PackageDownloadError, discard_overlay

        # A transport interruption can leave a verified route serving. Rejected
        # packages or models must fail before we can cache a timing decision.
        try:
            check = _time_gpu(self, python, flow, install=install)
        except (ConnectionError, TimeoutError, PackageDownloadError, TransportError) as exc:
            if not self.optional or lock_fault(exc) is not None:
                raise
            return self.unavailable(term.reason(exc))
        result = self._settle(check)
        if result.outcome == 'cpu':
            # Only a clear loss: after a noisy timing or a refusal by the driver, Daecore advises to try again.
            discard_overlay(Path(python).parent.parent, self.gpu.mode)
        return result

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
    from daecore.inference.model_progress import show_download
    from daecore.package_install import overlay_download_bytes

    gpu, hardware = trial.gpu, trial.hardware
    if install:
        size = overlay_download_bytes(gpu.mode)
        flow.stage('apply', 'Downloading the GPU files', detail=f'about {term.format_bytes(size)}' if size else None)
        try:
            ensure_runtime_provider(runtime_install_plan(gpu.mode), python_executable=python)
        except ProviderRefused as refused:
            return speed_check.refused(gpu, hardware, refused.cause)
    if trial.cached is not None:
        return trial.cached
    speed_check.stage_models(show_download)
    flow.stage('apply', 'Timing the GPU against the CPU', detail='a few minutes at most')
    return speed_check.time_device(gpu, hardware, python=python, unstable_keeps=trial.unstable_keeps)


def _show_timing(check):
    route = 'the GPU' if check.kept == 'gpu' else 'the CPU'
    if check.outcome in ('refused', 'unstable'):
        detail = f'{check.reason}. Update the GPU driver, then check again' if check.outcome == 'refused' else check.reason
        term.step('warn', f'Kept {route}', detail=detail, fix=ACCELERATOR_RECHECK_COMMAND, stream=sys.stdout)
    else:
        # Which device serves, and why, outlasts this run's progress rows.
        term.step('info', f'Kept {route}', detail=check.reason, persistent=True, stream=sys.stdout)
