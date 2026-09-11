"""The hidden exact `models prepare` recovery command.

Installation and update prepare models before activation, and startup
never downloads or stages; this route exists for guided recovery when
Doctor or a readiness refusal proves bundles are missing or corrupt.
Explicit invocation is consent — the command disclosed what it is, and
the run starts by disclosing exactly what it would transfer.
"""
from __future__ import annotations

import contextlib
import sys
import threading
import time
from contextlib import nullcontext

from daecore.cli import exit_codes


def _fmt_bytes(count: int | None) -> str:
    if not count:
        return '0 MiB'
    mib = count / (1 << 20)
    if mib >= 1024:
        return f'{mib / 1024:.1f} GiB'
    return f'{mib:.0f} MiB'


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
                task.set_note(
                    f'≤ {_fmt_bytes(remaining)} remaining'
                    if remaining else 'Checking files and running a model test'
                )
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
        from daecore.inference.lora_reranker import RERANK_BUNDLE_SPECS
        from daecore.inference.model.status import selected_reranker_realization

        model_id = str(config.reranker_model)
        realization = selected_reranker_realization(model_id)
        return RERANK_BUNDLE_SPECS[model_id].managed_bundle() if realization is not None else None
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
        label = 'Preparing embedding model' if role == 'embedder' else f'Preparing {role}'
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
    update runs it through the new runtime, and Doctor names this exact command
    when diagnosis proves it is needed. All mutation owners produce the same
    on-disk state for the same fault. Exit codes: 0 when every configured role was delivered,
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
    # Disclose the owed work before any transfer: the missing bundles, the
    # expected bytes when known, and the disk they need. The plan and the run
    # resolve bundles through the same status/registry authority, so what is
    # shown is what is staged. A provable shortfall refuses here, before any
    # byte moves; an unknown size is reported as unknown, never invented.
    from daecore.inference.model.prepare import preparation_plan

    plan = preparation_plan(config)
    for transfer in plan.transfers:
        size = (
            f'{_fmt_bytes(transfer.download_bytes)} to download'
            if transfer.download_bytes is not None
            else 'download size unknown'
        )
        parts = f'{len(transfer.artifacts)} artifact(s)' if transfer.artifacts else 'state unknown'
        term.step(
            'info',
            f'{transfer.role} transfer owed',
            detail=f'{transfer.identity} — {parts} · {size}',
            stream=sys.stdout,
        )
    if plan.transfers:
        # Known sizes always show; an unknown remainder is flagged, never
        # allowed to erase the bytes that ARE known.
        if plan.known_download_bytes:
            total_part = f'{_fmt_bytes(plan.known_download_bytes)} to download'
            if plan.has_unknown_sizes:
                total_part += ' plus an unknown remainder'
        elif plan.has_unknown_sizes:
            total_part = 'total download size unknown'
        else:
            total_part = f'{_fmt_bytes(0)} to download'
        term.step(
            'info',
            'transfer total',
            detail=(
                total_part
                + ' · '
                + (f'{_fmt_bytes(plan.free_disk_bytes)} free on the model volume'
                   if plan.free_disk_bytes is not None
                   else 'free disk space unknown')
            ),
            stream=sys.stdout,
        )
    if plan.disk_sufficient is False:
        term.step(
            'fail',
            'not enough disk space for model preparation',
            detail=(
                f'requires at least {_fmt_bytes(plan.known_required_disk_bytes)} '
                f'but only {_fmt_bytes(plan.free_disk_bytes)} is free; nothing '
                'was downloaded'
            ),
            stream=sys.stderr,
        )
        # Automatic cleanup runs in the daemon, which a full disk may be
        # preventing from starting at all. Name the exact recovery command so
        # the operator is not left to discover it.
        term.fix_hint(
            'daecore store prune  (preview reclaimable recovery artifacts; '
            'add --apply to delete them)',
            stream=sys.stderr,
        )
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
                detail=(
                    'downloading only missing or unverified bytes'
                    if plan.transfers
                    else 'all bundles verified; probing only'
                ),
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
