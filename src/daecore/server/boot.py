"""Startup readiness and noncritical background initialization."""
from __future__ import annotations

import sys
import time
from pathlib import Path

from daecore import exception_text, file_probe
from daecore.relay_support.diagnostics import stderr_note
from daecore.server import boot_profile
from daecore.server import health as server_health
from daecore.server.lifecycle import get_context


def _background_boot(*, start_lifecycle_services: bool = True) -> None:
    """Start the watcher and housekeeping separately from recall readiness."""
    from daecore.server.boot_profile import stage as _profile

    get_context().activate_document_reader(daemon=start_lifecycle_services)
    if start_lifecycle_services:
        # Hardware discovery can start subprocesses. Keep it off the listener.
        try:
            server_health.accelerator_info_cached()
        except Exception as exc:  # noqa: BLE001 - visibility is noncritical
            stderr_note(f"daecore: accelerator visibility skipped ({exc})")
        # Recognising a managed host's sandbox on the private-posture read
        # needs the host inventory planned, which parses every host file.
        # Plan it here, off the /health path, so a read only compares stamps.
        try:
            t = time.perf_counter()
            server_health.host_sandboxes_cached(wait=True)
            _profile('host_sandboxes_plan', (time.perf_counter() - t) * 1000)
        except Exception as exc:  # noqa: BLE001 - a grant then reads as exposure
            stderr_note(f"daecore: host sandbox recognition skipped ({exc})")
        server_health._report_home_posture()
        try:
            t = time.perf_counter()
            get_context().watchers.start_corpus()
            _profile('file_watcher_start', (time.perf_counter() - t) * 1000)
        except Exception as exc:  # noqa: BLE001 - one service failing to start must not stop boot
            stderr_note(f"daecore: file watcher boot failed ({exc})")
        # Sibling to the watcher, never nested inside it: a corpus-watching
        # failure must not strand mirrored native memory.
        try:
            t = time.perf_counter()
            get_context().watchers.start_native()
            _profile('native_memory_sync_start', (time.perf_counter() - t) * 1000)
        except Exception as exc:  # noqa: BLE001 - one service failing to start must not stop boot
            stderr_note(f"daecore: native memory sync boot failed ({exc})")
    _run_boot_housekeeping(_profile)


def _read_every_memory(store) -> None:
    """Decode each memory once, so a damaged one is set aside before anything relies on it."""
    with boot_profile.timed('memory_store_validate'):
        store.list_records(include_inactive=True)


def _finish_store_check(store) -> None:
    """After a planned stop: check every row beside the first reads. Writes wait for it."""
    from daecore.daemon.quiescence import background_mutation_unit

    try:
        with boot_profile.timed('memory_store_check'):
            store.finish_check()
    except InterruptedError:
        return  # The service is stopping; its next start checks first.
    except Exception as exc:  # noqa: BLE001 - every later call opens the store again and reports what it meets
        stderr_note(f'daecore: the memory store failed its check after this start ({exc})')
        get_context().discard_store(store)
        return
    try:
        with background_mutation_unit('memory-store-initialize') as admitted:
            if admitted:
                _read_every_memory(store)
    except Exception as exc:  # noqa: BLE001 - a read that meets a damaged memory still sets it aside itself
        stderr_note(f'daecore: reading every memory after this start stopped early ({exc})')


def _run_boot_housekeeping(profile) -> None:
    """Run the erasure check early. Each tool still checks before serving."""
    try:
        from daecore.memory.canonical.erasure_ledger import (
            daecore_home_for,
            erasure_ledger_path,
        )

        t = time.perf_counter()
        config = get_context().config()
        if file_probe.path_exists(erasure_ledger_path(daecore_home_for(config))):
            # MemoryStore owns the one synchronous due-request + generation
            # convergence gate. Boot only activates that same boundary early.
            get_context().memory_store()
        profile('erasure_startup_convergence', (time.perf_counter() - t) * 1000)
    except Exception as exc:  # noqa: BLE001 — tool entry remains fail-closed
        stderr_note(f"daecore: startup erasure convergence deferred ({exc})")

    try:
        from daecore.daemon.drift_state import capture as _capture_drift
        from daecore.daemon.quiescence import background_mutation_unit

        t = time.perf_counter()
        with background_mutation_unit('package-convergence') as admitted:
            if not admitted:
                stderr_note('daecore: startup drift snapshot deferred by maintenance')
                return
            _capture_drift(get_context().config(), source='daemon')
        profile('drift_snapshot', (time.perf_counter() - t) * 1000)
    except Exception as exc:  # noqa: BLE001 — boot must survive a detection hiccup
        stderr_note(f"daecore: startup drift snapshot skipped ({exc})")


def common_boot(*, start_lifecycle_services: bool = True) -> None:
    """Only the singleton HTTP daemon owns the lifecycle services."""
    from daecore.inference.model.assets import enforce_read_only_model_opens
    from daecore.security.lock_state import snapshot as _lock_snapshot

    # Locked startup offers diagnostics without touching the content plane.
    lock_snap = _lock_snapshot()
    if lock_snap.locked:
        enforce_read_only_model_opens()
        get_context().readiness.begin(
            locked_reason=str(getattr(lock_snap, 'reason', None) or 'store locked'),
        )
        return

    from daecore.config import pin_daemon_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    config = get_context().config()
    pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
    pin_daemon_config(config)

    # Recover runtime and index pointers before opening the store.
    with boot_profile.timed('execution_profile'):
        _reassert_execution_profile()

    from daecore.classifier.installation import read_installation
    from daecore.daemon.classifier_setup import reconcile_absence
    from daecore.daemon.quiescence import background_mutation_unit

    # An interrupted removal has already fenced old workers. Finish its purge
    # before opening the content plane.
    if read_installation().cleanup_pending:
        with background_mutation_unit('classifier-installation') as admitted:
            if not admitted:
                raise RuntimeError('classifier installation recovery is waiting for maintenance or enablement')
            _removed, cache = reconcile_absence(config)
            if cache is not None and cache.errors:
                stderr_note('daecore: classifier model cleanup remains incomplete; run daecore update --models --classifier remove')
    enforce_read_only_model_opens()

    _open_memory_store(start_lifecycle_services)

    # An undrained progress pipe can block the bind path.
    try:
        from daecore.inference.model.assets import suppress_staging_progress
        suppress_staging_progress()
    except Exception as exc:  # noqa: BLE001 — quieting is best-effort
        stderr_note(f"daecore: staging progress not suppressed ({exc})")

    readiness = get_context().readiness
    if start_lifecycle_services:
        readiness.begin(daemon=True)
    else:
        readiness.begin()
    try:
        get_context().run_background(
            'daecore-boot',
            lambda: _background_boot(start_lifecycle_services=start_lifecycle_services),
        )
    except RuntimeError as exc:
        stderr_note(f'daecore: background boot skipped ({exc})')


def _open_memory_store(start_lifecycle_services: bool) -> None:
    try:
        from daecore.daemon.quiescence import background_mutation_unit

        admission_started = time.perf_counter()
        with background_mutation_unit("memory-store-initialize") as admitted:
            boot_profile.stage(
                'memory_store_admission', (time.perf_counter() - admission_started) * 1000,
            )
            if admitted:
                with boot_profile.timed('memory_store_open'):
                    store = get_context().memory_store(after_planned_stop=start_lifecycle_services)
                if store.check_owed:
                    get_context().run_background('daecore-store-check', lambda: _finish_store_check(store))
                else:
                    _read_every_memory(store)
    except Exception as exc:  # noqa: BLE001 - health reports an unavailable plane
        stderr_note(f"daecore: memory store initialization skipped ({exc})")


def _reassert_execution_profile() -> None:
    """Check the recorded profile without selecting a new one."""
    from daecore.inference import profile as execution_profile

    active = execution_profile.active_profile()
    if active.provenance != 'record':
        if active.detail:
            stderr_note(
                f"daecore: execution profile serves the CPU floor "
                f"({active.provenance}): {active.detail}",
            )
        return
    try:
        import importlib.metadata as metadata

        import onnxruntime as ort

        from daecore.inference.accelerator import available_provider_names, runtime_install_plan

        providers = available_provider_names()
    except Exception as exc:  # noqa: BLE001 — an unreadable runtime is itself suspect
        execution_profile.record_suspect(
            'profile',
            f'ONNX runtime could not be inspected at boot '
            f'({exception_text.reason(exc)}); repair: '
            f'{execution_profile.PROFILE_STATE_REPAIR}',
        )
        return
    record = active.record
    assert record is not None
    mismatches: list[str] = []
    expected_version = str(record.active_runtime['onnx_runtime_version'])
    if str(ort.__version__) != expected_version:
        mismatches.append(
            f'ONNX Runtime is {ort.__version__}, expected {expected_version}'
        )
    plan = runtime_install_plan(active.profile.mode)
    mismatches.extend(_distribution_mismatches(metadata, plan.install_requirements))
    recorded_target = record.active_runtime.get('runtime_target')
    if recorded_target is not None:
        try:
            target_matches = Path(str(recorded_target)).resolve() == Path(
                sys.prefix
            ).resolve()
        except OSError:
            target_matches = False
        if not target_matches:
            mismatches.append('this process is not running from the recorded runtime')
    mismatch = _provider_mismatch(active.profile, plan.provider, providers)
    if mismatch:
        mismatches.append(mismatch)
    if mismatches:
        reason = '; '.join(mismatches) + (
            f'; repair: {execution_profile.PROFILE_STATE_REPAIR}'
        )
        stderr_note(f"daecore: {reason}")
        execution_profile.record_suspect('profile', reason)
        return
    if 'profile' in (record.suspect or {}):
        # The recorded mode's requirement is realized again; only the
        # boot-scoped profile marker clears — role-scoped degradations stay.
        execution_profile.clear_suspect('profile')


def _distribution_mismatches(metadata, requirements):
    for requirement in requirements:
        distribution, expected = requirement.rsplit('==', 1)
        distribution = distribution.split('[', 1)[0]
        try:
            actual = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            yield f'{distribution} is not installed'
            continue
        if actual != expected:
            yield f'{distribution} is {actual}, expected {expected}'


def _provider_mismatch(profile, expected, providers) -> str | None:
    # DirectML must flag a stale overlay even when the expected provider is present.
    priority = ('DmlExecutionProvider', 'CUDAExecutionProvider', 'WebGpuExecutionProvider', 'CPUExecutionProvider')
    lead = next((name for name in priority if name in providers), None)
    if lead != expected:
        return (f'recorded profile is {profile.profile_id} but this runtime '
                f'realizes {lead or "no supported provider"}, expected {expected}')
    from daecore.runtime_contracts import runtime_mode_for_provider

    mode = runtime_mode_for_provider(lead)
    if mode != profile.mode:
        return f'native backend is {mode}, expected {profile.mode}'
    return None
