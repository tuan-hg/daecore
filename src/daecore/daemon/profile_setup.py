"""Configure acceleration through the existing verified runtime transaction."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from daecore import term
from daecore.daemon import activation, runtime, switching, update, update_state, update_transaction
from daecore.daemon.runtime.packages import capture_packages


def configure_accelerator(mode: str, *, expected_profile: str | None = None,
                          requested_source: str = 'explicit') -> int:
    """Keep installed package bytes while changing the supported execution profile."""
    lock = update.acquire_update_lock(switching.update_lock_path())
    if lock is None:
        term.step('fail', 'Another runtime change is running', stream=sys.stderr)
        return 1
    from daecore.inference.accelerator import runtime_install_plan

    try:
        title = f'Switching acceleration to {runtime_install_plan(mode).label}'
    except ValueError:
        title = 'Choosing acceleration for this device'
    try:
        with term.lifecycle(title, stream=sys.stdout) as flow:
            try:
                return _configure(mode, lock, flow, expected_profile=expected_profile,
                                  requested_source=requested_source)
            except (OSError, ValueError, RuntimeError) as exc:
                term.step('fail', 'Acceleration setup stopped', detail=str(exc), stream=sys.stderr)
                flow.finish('failed', detail='see the reported failure before retrying')
                return 1
    finally:
        lock.release()


def _configure(mode, lock, flow, *, expected_profile=None, requested_source='explicit'):
    from daecore import package_build
    from daecore.enablement import sentinel_state
    from daecore.inference import profile
    from daecore.inference.accelerator import runtime_install_plan, verify_runtime_provider
    from daecore.operation_files import WorkArea
    from daecore.package_install import install_wheels, runtime_executable
    from daecore.paths import home

    recovered = update_transaction.recover_pending(update_lock=lock)
    if recovered is not None and recovered.status not in {'committed', 'failed-restored'}:
        raise RuntimeError(f'earlier runtime change still requires recovery: {recovered.detail}')
    resolution = profile.resolve_requested(mode)
    if expected_profile is not None and resolution.profile.profile_id != expected_profile:
        raise RuntimeError('the available profile changed after approval; review installation again')
    current = runtime.current_target()
    predecessor = current or Path(sys.prefix)
    pre_python = str(runtime_executable(predecessor, 'python'))
    state = profile.load_state_strict()
    if (current is not None and state is not None and state.active_profile == resolution.profile.profile_id
            and state.requested_mode == mode and state.requested_source == requested_source
            and state.pending is None
            and state.acceleration_unfinished is None
            and state.verification.get('result') == 'pass'
            and profile.effective_suspect(profile.active_profile()) is None
            and verify_runtime_provider(runtime_install_plan(resolution.profile.mode), python_executable=pre_python)[0]):
        runtime.publish_seed_launcher(current)
        intent_error = reconcile_assurance_intents(source='setup')
        if intent_error is not None:
            raise RuntimeError(f'acceleration health registration failed: {intent_error}')
        flow.finish('complete', detail=f'{resolution.profile.label} is already configured and verified')
        return 0

    flow.stage('preflight', 'Verifying the installed package', detail='the Daecore release will stay the same')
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
        root = update.default_runtime_root()
        separator = '.' if '+' in snapshot.version else '+'
        name = f'{snapshot.version}{separator}{resolution.profile.mode}'
        pending = update_state.read_pending_update_state()
        protected = [path for path in (switching.durable_pending_target(),
                     Path(pending.runtime_target) if pending is not None else None) if path is not None]
        name, _notes = update.resolve_candidate_target(root, name, current_runtime=current, protected=protected)
        core_identity = package_build.installed_core_identity(predecessor)

        def install(candidate, _version):
            install_wheels(str(runtime_executable(candidate, 'python')), snapshot.wheels)
            snapshot.verify_and_restore_origins(candidate)
            if core_identity is not None:
                package_build.record_core_identity(candidate, core_identity)

        next_state = replace(prior, runtime_target=str(root / f'daecore-{name}'), checked_at=time.time())
        request = activation.UpdateActivationRequest(
            target_version=name, candidate_version=snapshot.version, requirement_version=snapshot.version,
            runtime_root=root, requested_mode=mode, requested_source=requested_source, skip_models=False,
            restart_daemon=sentinel_state(scope='user') == 'enabled',
            predecessor_exe=str(runtime_executable(predecessor, 'daecore')),
            new_update_state=update_state.update_state_payload(next_state),
            pip_install=install, explicit_accelerator=True,
        )
        flow.stage('apply', f'Preparing {resolution.profile.label}', detail=f'keeping Daecore {snapshot.version}')

        def notify(kind, label, detail=None):
            if kind == 'stage':
                flow.stage('apply', label, detail=detail)
            else:
                term.step('warn' if kind == 'warn' else 'info', label, detail=detail, stream=sys.stdout)

        outcome = activation.run_update_transition(request, update_lock=lock, notify=notify)
        if outcome.status != 'committed':
            term.step('fail', 'Acceleration change did not finish', detail=outcome.detail, stream=sys.stderr)
            term.fix_hint(f'daecore setup --accelerator {mode}', stream=sys.stderr)
            flow.finish('failed', detail='previous runtime restored' if outcome.status == 'failed-restored'
                        else 'the recovery result above describes what remains')
            return 1
        if outcome.target_dir is None or runtime.current_target() != outcome.target_dir:
            raise RuntimeError('the configured runtime did not become current')
        observed = update_state.read_update_state()
        if not update_state.same_update_provenance(observed, next_state):
            raise RuntimeError('the configured runtime receipt did not verify')
        runtime.publish_seed_launcher(outcome.target_dir)
        intent_error = reconcile_assurance_intents(source='setup')
        if intent_error is not None:
            raise RuntimeError(f'acceleration is active, but its health registration failed: {intent_error}')
        flow.finish('complete', detail=f'{resolution.profile.label} configured · Daecore {snapshot.version} retained')
        return 0


def reconcile_assurance_intents(*, source='update') -> str | None:
    """Register the verified acceleration capability after a runtime change."""
    from daecore import __version__
    from daecore.assurance_runtime.builtin import reconcile_builtin_intents

    try:
        reconcile_builtin_intents(
            source=source, source_version=__version__,
            managed_capability_ids=frozenset({'models.acceleration'}),
            enabled_capability_ids=frozenset({'models.acceleration'}),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        return term.reason(exc)
    return None
