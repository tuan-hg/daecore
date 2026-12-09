"""Render model preparation outcomes and bounded staging progress."""
from __future__ import annotations

import contextlib
import sys
import threading

from daecore.term import format_bytes


def report_capacity_preparation(preparation, *, rerun: str, stream, error_stream=None) -> bool:
    """Show measured space separately from removal and refuse unproved capacity."""
    from daecore import term

    error_stream = stream if error_stream is None else error_stream
    plan = preparation.after
    cleanup = preparation.cleanup
    if cleanup is not None:
        removed = cleanup['bytes_removed']
        term.step('info', 'Cleanup',
                  detail=(f'removed {format_bytes(removed)} of file data' if removed else
                          'no file data removed'), stream=stream)
        if cleanup['errors']:
            term.step('warn', 'Cleanup incomplete', detail=cleanup['errors'][0], stream=error_stream)
        if cleanup['deferred']:
            term.step('info', 'Cleanup deferred',
                      detail=(f'{term.count(cleanup["deferred"], "item")} still protected or busy; '
                              f'{term.for_details("daecore status -v")}'),
                      stream=stream)
        before = preparation.before.free_disk_bytes
        if before is not None and plan.free_disk_bytes is not None:
            term.step('info', 'Volume free space',
                      detail=f'{format_bytes(before)} before · {format_bytes(plan.free_disk_bytes)} after', stream=stream)
    if plan.transfers:
        bound = 'at least ' if plan.has_unknown_sizes else ''
        installed_bound = 'at least ' if any(item.installed_bytes is None for item in plan.transfers) else ''
        available = f'{format_bytes(plan.free_disk_bytes)} available' if plan.free_disk_bytes is not None else 'available space unknown'
        term.step('info', 'Disk space',
                  detail=f'{installed_bound}{format_bytes(plan.known_installed_bytes)} installed output · '
                         f'{bound}{format_bytes(plan.known_required_disk_bytes)} peak additional · {available}', stream=stream)
    if preparation.allowed:
        return True
    if preparation.sufficient is None:
        term.step('fail', 'Cannot establish disk capacity for model preparation',
                  detail='required sizes or available space are unknown; nothing was downloaded',
                  fix=f'check model storage with `daecore doctor -v`, then run `{rerun}`', stream=error_stream)
        return False
    term.step(
        'fail', 'Not enough disk space for model preparation',
        detail=(f'requires at least {format_bytes(plan.known_required_disk_bytes)} but only '
                f'{format_bytes(plan.free_disk_bytes)} is free; nothing was downloaded'),
        fix=(f'free {format_bytes(plan.known_required_disk_bytes - plan.free_disk_bytes)} '
             f'on the model volume, then run {rerun}'),
        stream=error_stream,
    )
    return False


def prepare_or_refuse(config, *, rerun: str, stream, collect, capacity, require_mapping):
    """Prepare the models, or refuse before downloading when the work
    cannot fit; ``None`` after a refusal. The caller supplies the shared
    capacity preparation, its bound post-preparation model collection and
    the bound relevance-mapping check."""
    from daecore.inference.model_preparation import prepare_models

    if not report_capacity_preparation(capacity(), rerun=rerun, stream=stream):
        return None
    return prepare_models(
        config, observe=model_preparation_observer(config, rerun=rerun), collect=collect,
        require_mapping=require_mapping,
    )


class _RoleReport:
    """What a role's row hears from preparation: each wait, then the outcome."""

    def __init__(self, show_wait):
        self.outcomes: list = []
        self._show_wait = show_wait

    def __call__(self, outcome) -> None:
        self.outcomes.append(outcome)

    def waiting(self, refusal) -> None:
        self._show_wait(_waiting_note(refusal))


def _is_terminal(stream) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def _waiting_note(refusal) -> str:
    """The row's words while a check waits out a temporary refusal: for
    memory, what is free against what the check needs."""
    from daecore.inference.failures import memory_kind
    from daecore.term.rendering import measured

    if not refusal.capacity_refused:
        return 'Waiting for other model work'
    need, free = refusal.evidence.required_bytes, refusal.evidence.available_bytes
    figures = f' · {measured(free, need, unit="bytes")}' if need and free is not None else ''
    return f'Waiting for free {memory_kind(refusal)}{figures}'


def _staging_note(
    task, bundle, stop: threading.Event, note_lock: threading.Lock, waiting: list,
) -> None:
    """Show the bytes staged so far as the row's bar while a bundle stages: a
    lower bound, so the bar never runs ahead of the download. Once the bytes
    are there the row says what the check is doing, or what it waits for.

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
            with note_lock:
                if stop.is_set():
                    return
                if done < total:
                    task.measure(done, total, unit='bytes')
                else:
                    task.set_note(waiting[0] or 'Checking files and running a model test')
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
        from daecore.inference.model_status import selected_reranker_realization
        from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS

        model_id = str(config.reranker_model)
        realization = selected_reranker_realization(model_id)
        return RERANK_BUNDLE_SPECS[model_id].managed_bundle() if realization is not None else None
    if role == 'classifier':
        from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

        return CLASSIFIER_BUNDLE.managed_bundle()
    return None



def model_preparation_observer(config, *, rerun: str, fixes: bool = True):
    """A ``prepare_models`` observer: one live task row per role, with a byte
    bar while the bundle stages, ending in the glyph the outcome earned —
    ``✓`` ready, ``▲`` documented degradation, ``✗`` failure. A degraded role
    must never render as a failed one: the ▲ row IS the honest record. A
    check that waits for memory says so on its row while it waits. A refused
    folder, or a check that never got its memory, follows its row with a fix
    ending in ``rerun``, the command that prepares the models again, unless
    ``fixes`` is false because the calling command closes with the fix."""
    from daecore import term
    from daecore.inference.model_preparation import PREPARE_DEGRADED, PREPARE_READY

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
            waiting: list = [None]

            def show_wait(note: str) -> None:
                with note_lock:
                    first = waiting[0] is None
                    waiting[0] = note
                    if not stop.is_set():
                        task.set_note(note)
                # Output that is not a live terminal shows no row until the
                # check ends, so it gets one line when the wait begins. The
                # line is lasting: inside a command's flow, captured output
                # keeps no passing row.
                if first and not _is_terminal(sys.stdout):
                    term.step('info', note, persistent=True, stream=sys.stdout)

            ticker = None
            if bundle is not None:
                ticker = threading.Thread(
                    target=_staging_note,
                    args=(task, bundle, stop, note_lock, waiting),
                    name=f'daecore-models-progress-{role}',
                    daemon=True,
                )
                ticker.start()
            report = _RoleReport(show_wait)
            reported = report.outcomes
            failure = None
            try:
                yield report
            except BaseException as exc:
                failure = exc
                raise
            finally:
                stop.set()
                if ticker is not None:
                    ticker.join(timeout=2.0)
                outcome = reported[0] if reported else None
                # Under the note lock: the bounded join can return with the
                # ticker still mid-walk, and its next note must not repaint
                # a finalized row.
                try:
                    with note_lock:
                        if isinstance(failure, KeyboardInterrupt):
                            task.stop('interrupted')
                        elif failure is not None or outcome is None:
                            task.stop('fail', detail='preparation did not complete')
                        elif outcome.state == PREPARE_READY:
                            task.stop(detail=detail)
                        else:
                            task.stop('warn' if outcome.state == PREPARE_DEGRADED else 'fail',
                                      detail=outcome.detail, path=outcome.path,
                                      fix=f'{outcome.remedy}, then run {rerun}' if fixes and outcome.remedy
                                      else None)
                except Exception:  # noqa: BLE001 - final display failure must not replace preparation failure
                    if failure is None:
                        raise

    return observe
