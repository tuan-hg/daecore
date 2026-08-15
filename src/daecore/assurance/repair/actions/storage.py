"""Verified removal of retired plaintext write-queue residue.

The retired pre-closure memory write path journaled full record bodies to a
plaintext application-WAL (``write_queue.wal.jsonl`` and its dead-letter
sidecar). Current code has no producer for those files, but any daemon still
running a pre-closure runtime re-creates them on every memory write — so the
residue recurs until the stale-daemon source is gone AND the file is removed.

Removal is gated on proof, not age: every line in the queue carries a record
id, and the file may be deleted only when the encrypted canonical store
answers a read for EVERY one of those ids. That is the "verify with reads,
not exit codes" contract the repair finding states, made executable. Record
ids are the only queue content this module ever surfaces; bodies are never
rendered.

The plaintext SERVING-INDEX arm and the heterogeneous residue classes (stamp
ledgers, forget snapshots) keep their manual paths — their heal is a rebuild
or an operator judgment, not a per-record read.
"""
from __future__ import annotations

import json
from pathlib import Path

from daecore.assurance.repair.actions.contracts import (
    RemediationContext,
    RemediationOutcome,
)


def _queue_residue_paths(config) -> list[Path]:
    """The write-queue residue files present on disk right now."""
    from daecore.assurance.repair.probes.storage import _plaintext_wal_residues

    return [path for path in _plaintext_wal_residues(config) if path.exists()]


def _verify_lines_served(path: Path, record_served) -> tuple[int, list[str]]:
    """``(verified_count, blocking_ids)`` for one queue file.

    A line blocks removal when it cannot be parsed, carries no record id, or
    names an id the encrypted store does not serve. Blocking entries are
    reported by id only — never content.
    """
    blocking: list[str] = []
    verified = 0
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            record_id = str(payload['id'])
        except (KeyError, TypeError, ValueError):
            blocking.append('<unparseable line>')
            continue
        if record_served(record_id):
            verified += 1
        else:
            blocking.append(record_id)
    return verified, blocking


def _lingering_exposure(config) -> list[str]:
    """Plaintext exposure the write-queue path cannot remove, by name.

    Mirrors the residue classes ``_check_plaintext_at_rest`` sweeps beyond
    the write queue (serving index, auxiliary residue, index sidecars) so
    ``fixed`` is only ever reported when the ACTIVATION finding it answers
    would actually clear on a re-run. Unverifiable counts as lingering —
    the check itself never counts an unreadable artifact as clean.
    """
    from daecore.assurance.repair.probes.storage import (
        _content_bearing_state,
        _plaintext_auxiliary_residues,
        _plaintext_index_residues,
        _serving_index_memory_probe,
    )

    lingering: list[str] = []
    index_state, index_detail = _serving_index_memory_probe(config)
    if index_state in ('exposed', 'unknown'):
        lingering.append(str(index_detail))
    try:
        residues = [
            *_plaintext_auxiliary_residues(config),
            *_plaintext_index_residues(config),
        ]
    except Exception as exc:  # noqa: BLE001 -- unresolved paths cannot prove clean
        lingering.append(
            f'plaintext artifact paths unresolved ({type(exc).__name__})'
        )
        residues = []
    for path in residues:
        if _content_bearing_state(path) in ('yes', 'unknown'):
            lingering.append(str(path))
    return lingering


def _remediate_plaintext_residue(ctx: RemediationContext) -> RemediationOutcome:
    """Remove write-queue residue whose every record the store provably serves.

    Per-file: all lines verified → the file is deleted (the encrypted store is
    the durable owner; the plaintext copy is redundant exposure). Any line
    unverified → the file is preserved untouched and the blocking ids are
    named. A failed store lookup counts as NOT served — verification errs
    toward preserving data, never toward deleting it.

    ``fixed`` requires the whole finding to clear: the plaintext-at-rest
    check also covers the serving index and non-queue residue this function
    deliberately does not touch, and the apply loop never re-runs the check
    — so a partial removal reports ``skipped`` with the remaining exposure
    named, keeping the run unresolved instead of green-lighting an
    ACTIVATION-severity finding that is still live on disk.
    """
    paths = _queue_residue_paths(ctx.config)
    if not paths:
        return RemediationOutcome(
            status='skipped',
            detail=(
                'no write-queue residue on disk; any remaining plaintext '
                'artifacts keep their manual paths'
            ),
        )
    if ctx.dry_run:
        names = ', '.join(path.name for path in paths)
        return RemediationOutcome(
            status='fixed',
            detail=(
                f'dry-run: would verify {len(paths)} write-queue file(s) '
                f'({names}) against the encrypted store and remove only '
                'fully-served ones'
            ),
        )
    try:
        from daecore.memory.store import MemoryStore

        store = MemoryStore(ctx.config, create=False)
    except Exception as exc:  # noqa: BLE001 - verification needs the store
        return RemediationOutcome(
            status='error',
            detail=(
                'encrypted store unavailable for verification '
                f'({type(exc).__name__}: {exc}); nothing was removed'
            ),
        )

    def _record_served(record_id: str) -> bool:
        try:
            return store.get(record_id) is not None
        except Exception:  # noqa: BLE001 - an errored read is not proof of serving
            return False

    removed: list[str] = []
    kept: list[str] = []
    for path in paths:
        try:
            before = path.stat()
            verified, blocking = _verify_lines_served(path, _record_served)
        except OSError as exc:
            kept.append(f'{path.name}: unreadable ({type(exc).__name__})')
            continue
        if blocking:
            kept.append(
                f'{path.name}: {len(blocking)} record(s) not proven served '
                f'(first: {blocking[0]})'
            )
            continue
        try:
            # The module docstring's live producer: a stale daemon appends on
            # every memory write, and the store reads above can take seconds.
            # A line landing after the read was never verified, so re-stat and
            # preserve the file when it changed — deleting it would destroy a
            # record the encrypted store has NOT proven it serves. The
            # stat-to-unlink window that remains is microseconds against the
            # read-to-unlink window this closes.
            after = path.stat()
            if (after.st_size, after.st_mtime_ns) != (
                before.st_size, before.st_mtime_ns
            ):
                kept.append(
                    f'{path.name}: changed during verification (a producer '
                    'is still writing); stop the stale daemon and re-run'
                )
                continue
            path.unlink()
        except OSError as exc:
            kept.append(
                f'{path.name}: verified but could not remove '
                f'({type(exc).__name__})'
            )
            continue
        removed.append(f'{path.name} ({verified} record(s) verified served)')

    lingering = _lingering_exposure(ctx.config)
    if removed and not kept and not lingering:
        return RemediationOutcome(
            status='fixed',
            detail='removed after read-verification: ' + ', '.join(removed),
        )
    if removed:
        detail = 'partial: removed after read-verification: ' + ', '.join(removed)
        if kept:
            detail += '; preserved: ' + '; '.join(kept)
        if lingering:
            detail += (
                '; plaintext exposure remains: ' + ', '.join(lingering)
                + ' — see the finding message for its manual heal'
            )
        return RemediationOutcome(status='skipped', detail=detail)
    return RemediationOutcome(
        status='skipped',
        detail='nothing removed; preserved: ' + '; '.join(kept),
    )


__all__ = ['_remediate_plaintext_residue']
