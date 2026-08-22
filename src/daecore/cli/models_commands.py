"""The models command group: read-only status and explicit preparation."""
from __future__ import annotations

import contextlib
import sys
import threading
import time
from contextlib import nullcontext

from daecore.cli import exit_codes, machine

_MODELS_STATUS_JSON_SCHEMA = 2


def _fmt_bytes(count: int | None) -> str:
    if not count:
        return '0 MiB'
    mib = count / (1 << 20)
    if mib >= 1024:
        return f'{mib / 1024:.1f} GiB'
    return f'{mib:.0f} MiB'


def _role_payload(record) -> dict:
    return {
        'role': record.role,
        'model': record.model_id,
        'posture': record.posture,
        'state': record.state,
        'ready': record.ready,
        'applicable': record.applicable,
        'hf_repo': record.hf_repo,
        'revision': record.revision,
        'realization': record.realization,
        'location': record.location,
        'expected_download_bytes': record.expected_download_bytes,
        'expected_installed_bytes': record.expected_installed_bytes,
        'missing_download_bytes': record.missing_download_bytes,
        'missing': list(record.missing),
        'corrupt': list(record.corrupt),
        'detail': record.detail,
    }


def _status_row(record) -> tuple[str, str]:
    """(step status, detail) for one role's human row.

    "verified" appears only for managed bundles whose exact registered bytes
    were hashed; custom and native bundles report presence, never
    verification."""
    from daecore.inference.model.status import POSTURE_MANAGED

    identity = record.model_id
    if record.realization:
        identity = f'{identity} [{record.realization}]'
    if record.posture == POSTURE_MANAGED:
        if record.state == 'verified':
            return 'ok', f'{identity} — verified at {record.location}'
        if record.state == 'not-applicable':
            return 'skip', f'{identity} — {record.detail}'
        if record.state == 'unknown':
            return 'warn', f'{identity} — {record.detail}'
        if record.state == 'staging':
            return 'warn', f'{identity} — staging in progress at {record.location}'
        if record.state == 'unstable':
            return 'warn', f'{identity} — files changed during verification; retry status'
        # What a prepare would actually transfer (the missing/corrupt
        # artifacts), not the whole manifest — falling back to the manifest
        # total only when the record carries no exact evidence.
        need_bytes = record.missing_download_bytes
        if need_bytes is None:
            need_bytes = record.expected_download_bytes
        if record.state == 'incomplete' and need_bytes == 0:
            return (
                'warn',
                f'{identity} — verification metadata incomplete; '
                'no artifact download expected',
            )
        need = _fmt_bytes(need_bytes)
        detail = f'{identity} — {record.state}; up to {need} to download'
        if record.detail:
            detail = f'{detail} ({record.detail})'
        return 'warn', detail
    posture = 'custom bundle' if record.posture == 'custom' else 'native cache'
    if record.ready:
        return 'ok', f'{identity} — {posture} present at {record.location} (unverified)'
    detail = f'{identity} — {posture} {record.state}'
    if record.detail:
        detail = f'{detail} ({record.detail})'
    return 'warn', detail


def cmd_models_status(args) -> int:
    """Read-only, offline: exact per-role evidence and nothing else.

    Never downloads, never writes; hashing present managed artifacts is the
    exact evidence behind every "verified" it prints."""
    import daecore.cli.retrieval_commands as _pkg
    from daecore import term
    from daecore.inference.model.cache import inspect_model_cache
    from daecore.inference.model.status import model_role_statuses

    as_json = bool(getattr(args, 'json', False))
    try:
        config = _pkg._load_config(args)
        records = model_role_statuses(config)
    except Exception as exc:  # noqa: BLE001 — one honest failure surface per form
        if as_json:
            machine.emit_error(str(exc), schema_version=_MODELS_STATUS_JSON_SCHEMA)
        else:
            term.step('fail', 'model status unavailable', detail=str(exc), stream=sys.stdout)
        return exit_codes.FAILED
    try:
        cache = inspect_model_cache()
    except Exception as exc:  # noqa: BLE001 — retain the independent role report
        if as_json:
            machine.emit_error(
                str(exc),
                schema_version=_MODELS_STATUS_JSON_SCHEMA,
                roles=[_role_payload(record) for record in records],
                cache=None,
            )
        else:
            for record in records:
                status, detail = _status_row(record)
                term.step(status, record.role, detail=detail, stream=sys.stdout)
            term.step(
                'fail',
                'cache status unavailable',
                detail=str(exc),
                stream=sys.stdout,
            )
        return exit_codes.FAILED
    preparation_owed = any(
        not record.ready and record.state != 'not-applicable'
        for record in records
    )
    actionable = bool(cache.blockers) or preparation_owed
    # Additive on schema 2: the execution-profile snapshot that governed the
    # per-role realizations above. None only when the snapshot itself fails.
    try:
        from daecore.inference.profile import status_snapshot

        profile_snapshot = status_snapshot(include_live=False)
    except Exception:  # noqa: BLE001 — role evidence stands on its own
        profile_snapshot = None
    if as_json:
        machine.emit_success(
            {
                'roles': [_role_payload(record) for record in records],
                'cache': cache.as_dict(),
                'execution_profile': profile_snapshot,
            },
            schema_version=_MODELS_STATUS_JSON_SCHEMA,
        )
        return exit_codes.DRIFT if actionable else exit_codes.OK
    if profile_snapshot is not None:
        profile_detail = (
            f"{profile_snapshot.get('label')} "
            f"({profile_snapshot.get('active_profile')})"
        )
        if profile_snapshot.get('provenance') != 'record':
            profile_detail += (
                f" — {profile_snapshot.get('provenance')}: "
                f"{profile_snapshot.get('repair')}"
            )
        term.step('info', 'execution profile', detail=profile_detail, stream=sys.stdout)
    for record in records:
        status, detail = _status_row(record)
        term.step(status, record.role, detail=detail, stream=sys.stdout)
    cache_detail = (
        f'{cache.managed_bundles} bundle(s) · '
        f'{_fmt_bytes(cache.unique_bundle_bytes)} unique payload'
    )
    if cache.hardlink_savings_bytes:
        cache_detail += f' · {_fmt_bytes(cache.hardlink_savings_bytes)} reused'
    if cache.staging_bytes:
        cache_detail += f' · {_fmt_bytes(cache.staging_bytes)} resumable staging'
    if cache.eligible_bundle_bytes:
        cache_detail += f' · {_fmt_bytes(cache.eligible_bundle_bytes)} eligible'
    if cache.blockers:
        cache_detail += ' · collection constrained'
    term.step('info', 'cache', detail=cache_detail, stream=sys.stdout)
    for blocker in cache.blockers[:3]:
        term.step(
            'warn',
            'cache collection constrained',
            detail=blocker,
            stream=sys.stdout,
        )
    if len(cache.blockers) > 3:
        term.step(
            'info',
            'additional cache blockers',
            detail=f'{len(cache.blockers) - 3} more; use --json for the complete list',
            stream=sys.stdout,
        )
    if preparation_owed:
        term.fix_hint('daecore models prepare', stream=sys.stdout)
    return exit_codes.DRIFT if actionable else exit_codes.OK


def _staging_note(
    task, bundle, stop: threading.Event, note_lock: threading.Lock,
) -> None:
    """Feed an honest upper-bound remaining-bytes note while a bundle stages.

    ``note_lock`` serializes each note against the observer's final
    ``task.stop`` — the walk below can outlast a bounded join, and a note
    landing after the row was finalized would repaint a stale line over the
    completed one."""
    from daecore.inference.model.assets import (
        artifact_path,
        bundle_staging_bytes,
        bundle_staging_dir,
        expected_download_bytes,
    )

    total = expected_download_bytes(bundle.artifacts)
    dest = bundle.dir()
    staging = bundle_staging_dir(dest)
    while not stop.wait(0.5):
        try:
            done = bundle_staging_bytes(dest)
            for item in bundle.artifacts:
                try:
                    if artifact_path(dest, item.local_path).stat().st_size != item.local_bytes:
                        continue
                except OSError:
                    continue
                done += item.download_bytes
                if item.installed_sha256 is not None:
                    # A transformed artifact's pristine hub copy stays in
                    # staging until end-of-stage cleanup; the walk above
                    # already counted it once.
                    with contextlib.suppress(OSError):
                        done -= artifact_path(
                            staging, item.source_path
                        ).stat().st_size
            remaining = max(0, total - done)
            with note_lock:
                if stop.is_set():
                    return
                task.set_note(f'≤ {_fmt_bytes(remaining)} remaining')
        except Exception:  # noqa: BLE001 — progress is cosmetic; a note fault
            continue       # must never spray a traceback into live output


def _tracked_bundle(role: str, config):
    """The managed bundle a role's preparation would stage, or None.

    Identity resolution only — no disk probes: this feeds the progress
    ticker, which must not hash a present bundle just to learn whether a
    role is managed."""
    if role == 'embedder':
        from daecore.inference.model.registry import embed_bundle

        model_id = str(config.embedder_model)
        return embed_bundle(model_id)
    if role == 'reranker':
        from daecore.inference.model.status import selected_reranker_realization

        realization = selected_reranker_realization(str(config.reranker_model))
        return realization.managed_bundle() if realization is not None else None
    if role == 'classifier':
        from daecore.inference.classifier import CLASSIFIER_BUNDLE

        return CLASSIFIER_BUNDLE.managed_bundle()
    return None


def _render_observer(config):
    """A ``prepare_models`` observer: one live task row per role, with byte
    notes while the bundle stages, ending in the glyph the outcome earned —
    ``✓`` ready, ``▲`` documented degradation, ``✗`` failure. A degraded role
    must never render as a failed one: the ▲ row IS the honest record."""
    from daecore import term
    from daecore.inference.model.prepare import PREPARE_DEGRADED, PREPARE_READY

    @contextlib.contextmanager
    def observe(role: str, detail: str):
        label = f'Preparing {role}' if role == detail else f'Preparing {role} {detail}'
        with term.task(label, stream=sys.stdout) as task:
            try:
                bundle = _tracked_bundle(role, config)
            except Exception:  # noqa: BLE001 — progress is cosmetic, never gates work
                bundle = None
            stop = threading.Event()
            note_lock = threading.Lock()
            ticker = None
            if bundle is not None:
                ticker = threading.Thread(
                    target=_staging_note,
                    args=(task, bundle, stop, note_lock),
                    name=f'daecore-models-progress-{role}',
                    daemon=True,
                )
                ticker.start()
            reported: list = []
            try:
                yield reported.append
            finally:
                stop.set()
                if ticker is not None:
                    ticker.join(timeout=2.0)
                outcome = reported[0] if reported else None
                # Under the note lock: the bounded join can return with the
                # ticker still mid-walk, and its next note must not repaint
                # a finalized row.
                with note_lock:
                    if outcome is None or outcome.state == PREPARE_READY:
                        task.stop(detail=detail)
                    elif outcome.state == PREPARE_DEGRADED:
                        task.stop('warn', detail=outcome.detail)
                    else:
                        task.stop('fail', detail=outcome.detail)

    return observe


def cmd_models_prepare(args, *, config_override=None, connected: bool = False) -> int:
    """Download, verify, and probe the configured models; report honestly.

    A rendering shell over the ONE shared orchestration
    (`inference.model.prepare.prepare_models`) — install calls this command,
    update runs it through the new runtime, Doctor repair calls the library
    directly, and all of them produce the same on-disk state for the same
    fault. Exit codes: 0 when every configured role was delivered,
    byte-verified, and functionally probed; 4 when a documented degradation
    stands (no supported reranker accelerator, or the classifier could not
    stage — fusion-only search / deterministic stamping); 1 when a required
    component failed. A failed embedder stops the run; a hard reranker
    failure still prepares the classifier before exiting 1. Probing runs on
    EVERY invocation, even when the bytes already
    verify: byte identity cannot prove a session still constructs after a
    runtime change, and update runs this through the new runtime for exactly
    that proof. The daemon owns in-memory loading in
    the background — a successful run means verified, servable bytes on
    disk, never a warm daemon.
    """
    import daecore.cli.retrieval_commands as _pkg
    from daecore import storage, term
    from daecore.inference.model.prepare import (
        PREPARE_DEGRADED,
        PREPARE_FAILED,
        prepare_models,
    )

    config = config_override if config_override is not None else _pkg._load_config(args)
    embedder = config.embedder_model
    reranker = config.reranker_model
    # The same release-identity check `make_embedder` / `make_reranker`
    # enforce at runtime (and `prepare_models` re-checks). This is defense in
    # depth for hand-built Config objects outside the authority loader.
    try:
        storage._check_model_allowed(
            embedder, storage.ALLOWED_EMBEDDER_MODELS, 'embedder',
        )
        storage._check_model_allowed(
            reranker, storage.ALLOWED_RERANKER_MODELS, 'reranker',
        )
    except ValueError as e:
        term.step('fail', 'model identity mismatch', detail=str(e), stream=sys.stdout)
        term.fix_hint('daecore reports stats', stream=sys.stdout)
        return exit_codes.FAILED
    lifecycle = (
        nullcontext(None)
        if connected
        else term.lifecycle('Model preparation', stream=sys.stdout)
    )
    with lifecycle as flow:
        if flow is not None:
            flow.stage(
                'resolved',
                'Resolving model bundles',
                detail=f'{embedder} · {reranker} · classifier',
            )
            flow.stage(
                'preflight',
                'Verifying registered artifacts',
                detail='downloading only missing or unverified bytes',
            )
        t0 = time.perf_counter()
        result = prepare_models(config, observe=_render_observer(config))
        failed = [o for o in result.roles if o.state == PREPARE_FAILED]
        degraded = [o.role for o in result.roles if o.state == PREPARE_DEGRADED]
        if failed or degraded:
            term.fix_hint('daecore models prepare', stream=sys.stdout)
        elapsed = term._fmt_secs(time.perf_counter() - t0)
        cache = result.cache
        if cache is not None and (cache.deleted or cache.errors or cache.blockers):
            if cache.deleted:
                term.step(
                    'info',
                    'model cache',
                    detail=(
                        f'removed {cache.deleted} stale item(s) · '
                        f'{_fmt_bytes(cache.bytes_removed)} addressed bytes'
                    ),
                    stream=sys.stdout,
                )
            elif cache.errors:
                term.step(
                    'warn', 'model cache', detail=cache.errors[0], stream=sys.stdout,
                )
            elif cache.blockers:
                term.step(
                    'info',
                    'model cache',
                    detail=cache.blockers[0],
                    stream=sys.stdout,
                )
        if flow is not None:
            if failed:
                flow.finish(
                    'failed',
                    detail=f'{failed[0].role} bundle could not be verified',
                )
                return exit_codes.FAILED
            flow.stage(
                'verify',
                'Verifying prepared bundles',
                detail=(
                    'registered manifests match'
                    if not degraded
                    else f'degraded roles skipped: {", ".join(degraded)}'
                ),
            )
            if degraded:
                flow.finish(
                    'partial',
                    detail=f'prepared with degradation ({", ".join(degraded)}) in {elapsed}',
                )
            else:
                flow.finish('complete', detail=f'models verified in {elapsed}')
        if failed:
            return exit_codes.FAILED
        return exit_codes.PARTIAL if degraded else exit_codes.OK
