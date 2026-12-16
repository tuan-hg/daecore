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
    """Daemon-owned background services and noncritical housekeeping.

    Model warm-up is owned by the readiness coordinator
    (`daecore.server.readiness`), which resolves the installed model posture
    and drives the critical recall warm on its own thread. This thread owns
    the installation-global lifecycle services (file watcher and native-memory
    sync) plus catch-up housekeeping that must never delay the HTTP bind. A
    direct stdio process skips only the singleton lifecycle services.
    """
    from daecore.server.boot_profile import stage as _profile

    get_context().activate_document_reader(daemon=start_lifecycle_services)
    if start_lifecycle_services:
        # Hardware/provider discovery can spawn PowerShell, nvidia-smi, and
        # ONNX Runtime probes. Populate its process-static cache here, off the
        # listener and /health paths; health must remain a cheap identity
        # boundary even while this optional detail is still unknown.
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
    """Converge erasure and drift evidence off the listener bind path.

    The MCP guard independently checks due forgets before every tool body, so
    moving this startup sweep to the background does not let an overdue record
    be served. It only prevents store scans and drift capture from making the
    relay look dead before the HTTP listener exists.
    """
    # Query telemetry is retained indefinitely; rotation archives rolls at
    # append time, so boot performs no telemetry maintenance or pruning.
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
    """Shared session boot: read-only model opens, store plane, readiness.

    Centralised so adding a new transport doesn't drift the boot sequence.
    ``start_lifecycle_services`` is true only for the singleton HTTP daemon.
    The readiness coordinator drives warm-up on its own thread because a cold
    ONNX load can exceed the MCP `initialize` deadline.
    """
    # Session startup opens verified installed models only. Arm process-wide
    # read-only model opens after removal recovery, so no serving path can download,
    # stage, or repair model artifacts; preparation belongs to setup and
    # update.
    from daecore.inference.model.assets import enforce_read_only_model_opens
    from daecore.security.lock_state import snapshot as _lock_snapshot
    # Locked startup is a content-blind diagnostic plane. Do not warm models,
    # inspect or prune query text, execute forgets, capture store drift, or
    # start the file watcher. The HTTP health/admin routes are registered by
    # the caller without any of these content-plane hooks. Readiness still
    # reaches a terminal state so the attachment boundary fails clearly.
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

    # Pair recovery must finish before startup mutates or accepts any content
    # plane. In particular, a directly launched daemon must not initialize the
    # store while another live process is between runtime/index pointer moves.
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

    # Establish the canonical memory plane before the daemon accepts content
    # requests. This is an admitted mutation, not a side effect of health:
    # fresh encrypted homes may need a key and initial schema, while existing
    # stores are only opened and validated.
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

    # Arm the cold-model admission gate for recall-class tools. Daemon serve
    # paths only: from here a cold singleton means a real multi-second ONNX
    # load that must never run inside a tool deadline (the post-timeout
    # watchdog would hard-exit the daemon mid-load and loop the next call
    # into the same fate). CLI/direct/test callers never arm it.

    # Keep model staging silent for the whole server process. A warmup-thread
    # download writes to an undrained pipe; progress output there fills the OS
    # buffer and blocks the bind path.
    try:
        from daecore.inference.model.assets import suppress_staging_progress
        suppress_staging_progress()
    except Exception as exc:  # noqa: BLE001 — quieting is best-effort
        stderr_note(f"daecore: staging progress not suppressed ({exc})")

    # One readiness owner drives the critical recall warm-up (or the
    # model-free / integrity-failure resolution) off the request path.
    # Recall-class admission waits on its completion event; conversation
    # attachment remains independent so diagnostics stay resident.
    get_context().readiness.begin()

    # The boot thread owns the file watcher and native-memory sync of the
    # singleton HTTP daemon; readiness above owns model warm-up.
    try:
        get_context().run_background(
            'daecore-boot',
            lambda: _background_boot(start_lifecycle_services=start_lifecycle_services),
        )
    except RuntimeError as exc:
        stderr_note(f'daecore: background boot skipped ({exc})')


def _reassert_execution_profile() -> None:
    """Boot-time realization check for the recorded profile.

    Verifies this process's in-process ONNX provider list actually realizes
    the recorded mode. A mismatch is persisted as a profile-wide suspect
    marker naming the repair; a clean match clears a stale one. Never
    re-derives the profile from whatever provider happens to import.
    """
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
    for requirement in plan.install_requirements:
        distribution, required_version = requirement.rsplit('==', 1)
        distribution = distribution.split('[', 1)[0]
        try:
            distribution_version = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            mismatches.append(f'{distribution} is not installed')
            continue
        if distribution_version != required_version:
            mismatches.append(
                f'{distribution} is {distribution_version}, '
                f'expected {required_version}'
            )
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
    # The runtime flavor is part of the profile identity, not merely an
    # available option. CPU and CUDA wheels share an import namespace; Vulkan
    # is registered separately. Exact lead-provider equality catches an overlay installed in
    # the wrong order instead of accepting whichever extra provider appears.
    expected_lead = plan.provider
    realized_lead = (
        # The retired DirectML wheel is a mismatch whatever else the runtime
        # offers, since an overlay or the Vulkan plugin can sit beside it.
        'DmlExecutionProvider' if 'DmlExecutionProvider' in providers
        else 'CUDAExecutionProvider' if 'CUDAExecutionProvider' in providers
        else 'WebGpuExecutionProvider' if 'WebGpuExecutionProvider' in providers
        else 'CPUExecutionProvider' if 'CPUExecutionProvider' in providers
        else None
    )
    if realized_lead != expected_lead:
        mismatches.append(
            f'recorded profile is {active.profile.profile_id} but this runtime '
            f'realizes {realized_lead or "no supported provider"}, expected '
            f'{expected_lead}'
        )
    else:
        from daecore.runtime_contracts import runtime_mode_for_provider

        realized_mode = runtime_mode_for_provider(realized_lead)
        if realized_mode != active.profile.mode:
            mismatches.append(f'native backend is {realized_mode}, expected {active.profile.mode}')
    if mismatches:
        reason = '; '.join(mismatches) + (
            f'; repair: {execution_profile.PROFILE_STATE_REPAIR}'
        )
        stderr_note(f"daecore: {reason}")
        execution_profile.record_suspect('profile', reason)
        return
    if record is not None and 'profile' in (record.suspect or {}):
        # The recorded mode's requirement is realized again; only the
        # boot-scoped profile marker clears — role-scoped degradations stay.
        execution_profile.clear_suspect('profile')
