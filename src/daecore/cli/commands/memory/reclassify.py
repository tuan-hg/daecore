"""Label owed memories and documents in the foreground.

The daemon's labeler does this work in the background. This command runs the
same batches here until nothing owed is due; while the daemon holds the
labeling lease, it shows the daemon's progress instead of labeling twice.
Interrupting it keeps every label already stored.
"""

from __future__ import annotations

import sys
import time

# How often owed work is counted again while labeling or waiting.
_COUNT_SECONDS = 2.0


def _emit_error(message: str, *, code: str, json_mode: bool, **details) -> None:
    if json_mode:
        from daecore.cli import machine

        machine.emit_error(
            message,
            code=code,
            **details,
        )


def _owed_payload(owed) -> dict:
    return {
        'memories': owed.memories,
        'passages': owed.passages,
        'inputs': owed.inputs,
        'retrying': owed.retrying,
        'due': owed.due,
    }


def _owed_text(owed, term) -> str:
    memories = term.count(owed.memories, 'memory', 'memories')
    if owed.passages is None:
        return f'{memories}; documents could not be counted'
    text = (f"{memories}, {term.count(owed.passages, 'document passage')} "
            f"({term.count(owed.inputs, 'distinct text')})")
    if owed.retrying:
        text += f"; {owed.retrying} waiting to retry after a failure"
    return text


def cmd_reclassify(args) -> int:
    """Label everything owed now, or report what is owed with ``--dry-run``."""
    from daecore import exit_codes, term
    from daecore.cli import machine
    from daecore.config import load_config
    from daecore.daemon.labeler import (
        Labeler,
        LabelingDeferred,
        LabelingUnavailable,
        labeling_lease,
    )
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    json_mode = bool(getattr(args, 'json', False))
    dry_run = bool(getattr(args, 'dry_run', False))
    stream = sys.stderr if json_mode else sys.stdout

    def refuse(label: str, exc: BaseException, code: str) -> int:
        term.step('fail', label, detail=str(exc), stream=sys.stderr)
        _emit_error(str(exc), code=code, json_mode=json_mode)
        return exit_codes.FAILED

    try:
        from daecore.classifier.installation import installed

        if not installed():
            return refuse('Classifier is not installed',
                          LabelingUnavailable('run daecore update --models --classifier install'),
                          'reclassify.unavailable')
        config = load_config()
        from daecore.inference.memory_budget import pin_gpu_reserve_mb

        pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
        if dry_run:
            try:
                existing = MemoryStore(config, create=False, recovery_ro=True)
            except StoreNotProvisionedError:
                existing = None
            try:
                owed = Labeler(config, None, existing.database if existing else None).owed()
            finally:
                if existing is not None:
                    existing.close()
            if json_mode:
                machine.emit_success(
                    {'disposition': 'preview', 'labeled': 0, 'owed': _owed_payload(owed), 'dry_run': True},
                )
            else:
                _show_owed(owed)
            return exit_codes.OK
        # Labels live in the canonical store, so a first run provisions it.
        store = MemoryStore(config)
    except LabelingUnavailable as exc:
        return refuse('Labeling unavailable', exc, 'reclassify.unavailable')
    except KeyboardInterrupt:
        term.cancelled('nothing was changed', stream=sys.stderr)
        _emit_error('labeling was interrupted before it started; nothing was changed',
                    code='reclassify.interrupted', json_mode=json_mode)
        return exit_codes.INTERRUPTED
    except Exception as exc:  # noqa: BLE001 -- contracted command boundary
        return refuse('Labeling could not start', exc, 'reclassify.preflight_failed')

    labeler = Labeler(config, store, store.database.projection_worker_database())
    labeled = 0
    try:
        start = labeler.owed()
        owed = start
        total = start.due or 0
        with term.Progress('Labeling memories and documents', total, stream=stream) as bar:
            counted_at = time.monotonic()
            while True:
                with labeling_lease() as held:
                    if held:
                        bar.set_note('')
                        while (batch := labeler.label_batch()).planned:
                            labeled += batch.labeled
                            if time.monotonic() - counted_at >= _COUNT_SECONDS:
                                owed, counted_at = labeler.owed(), time.monotonic()
                                bar.update(max(0, total - (owed.due or 0)))
                        owed = labeler.owed()
                        break
                if not owed.due:
                    break
                # The daemon holds the lease: show its progress until nothing is due.
                bar.set_note('labeling continues in the background')
                time.sleep(_COUNT_SECONDS)
                owed, counted_at = labeler.owed(), time.monotonic()
                bar.update(max(0, total - (owed.due or 0)))
            bar.update(total)
    except LabelingUnavailable as exc:
        return refuse('Labeling unavailable', exc, 'reclassify.unavailable')
    except LabelingDeferred as exc:
        term.step('warn', 'Labeling paused', detail=f'{exc}; the rest stays owed', stream=sys.stderr)
        term.fix_hint('daecore memory reclassify', stream=sys.stderr)
        _emit_error(str(exc), code='reclassify.deferred', json_mode=json_mode, labeled=labeled)
        return exit_codes.PARTIAL
    except KeyboardInterrupt:
        term.cancelled('labels already stored are kept; the rest stays owed', stream=sys.stderr)
        _emit_error('labeling was interrupted; labels already stored are kept and the rest stays owed',
                    code='reclassify.interrupted', json_mode=json_mode, labeled=labeled)
        return exit_codes.INTERRUPTED
    except Exception as exc:  # noqa: BLE001 -- contracted command boundary
        term.fix_hint('daecore status', stream=sys.stderr)
        return refuse('Labeling failed', exc, 'reclassify.failed')
    finally:
        try:
            labeler.close()
        finally:
            store.close()

    complete = owed.inputs == 0
    if json_mode:
        machine.emit_success(
            {
                'disposition': 'labeled' if complete else 'incomplete',
                'labeled': labeled,
                'owed': _owed_payload(owed),
                'dry_run': False,
            },
        )
    else:
        _show_labeled(labeled, owed, complete=complete)
    return exit_codes.OK if complete else exit_codes.PARTIAL


def _show_owed(owed) -> None:
    """Say what ``--dry-run`` found owed."""
    from daecore import term

    term.summary(f'Owed labels: {_owed_text(owed, term)}', ok=None if owed.due else True,
                 stream=sys.stdout)


def _show_labeled(labeled: int, owed, *, complete: bool) -> None:
    """Say how many texts were labeled, and what is still owed."""
    from daecore import term

    if complete:
        term.summary(f"Labeled {term.count(labeled, 'text')}; nothing is owed", stream=sys.stdout)
    else:
        term.summary(f"Labeled {term.count(labeled, 'text')}; still owed: {_owed_text(owed, term)}",
                     ok=None, stream=sys.stdout)


__all__ = ["cmd_reclassify"]
