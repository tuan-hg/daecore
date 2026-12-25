"""Release obsolete checkpoints under reader pins and a bounded cleanup budget."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from daecore import file_probe
from daecore._exclusive_lock import LockHeldError
from daecore.backup.checkpoint.contracts import (
    CheckpointError,
    checkpoint_reference,
    retained_checkpoint_ids,
)
from daecore.file_replace import while_busy
from daecore.operation_files.results import WorkError, WorkResult
from daecore.operation_files.work_area import WorkArea

from .verify import (
    CheckpointInUse,
    checkpoint_access,
    load_manifest,
)


def report_cleanup(outcomes) -> None:
    for outcome in outcomes:
        if outcome.status == 'failed':
            logging.getLogger(__name__).warning('checkpoint cleanup pending: %s', outcome.reason)


@dataclass(frozen=True)
class Retention:
    home: Path
    managed_root: Path
    boundary: Callable
    deadline: float

    def release(self, census, expected_boundary, *, now, just_created) -> tuple[WorkResult, ...]:
        inventory, outcomes = census.entries, census.outcomes
        # Even an incomplete census can safely release its excluded entries. Preserve the caller's copy.
        keep = retained_checkpoint_ids(inventory, now=now)
        if just_created is not None:
            keep.add(just_created)
        candidates = [item for item in inventory if item.checkpoint_id not in keep]
        if not candidates:
            return tuple(outcomes)
        try:
            pinned = WorkArea(self.home).retained_references(
                'transfer-rollback', deadline=self.deadline
            )
        except (OSError, WorkError) as exc:
            return (
                *outcomes,
                WorkResult(
                    self.managed_root, 'deferred', f'checkpoint dependencies are uncertain: {exc}'
                ),
            )
        entries = [
            entry
            for entry in candidates
            if checkpoint_reference(entry.checkpoint_id, entry.manifest_digest) not in pinned
        ]
        results = list(outcomes)
        for count, entry in enumerate(entries):
            if count >= 128 or time.monotonic() >= self.deadline:
                results.append(
                    WorkResult(self.managed_root, 'deferred', 'checkpoint cleanup budget exhausted')
                )
                break
            result = self._remove(entry, expected_boundary)
            if result is not None:
                results.append(result)
        return tuple(results)

    def _remove(self, entry, expected_boundary):
        assert entry.path is not None
        source = entry.path.absolute()
        try:
            if source.parent != self.managed_root.absolute() or file_probe.path_is_symlink(source):
                raise CheckpointError('managed checkpoint prune escaped its ring')
            if getattr(source.lstat(), 'st_file_attributes', 0) & 0x400:
                raise CheckpointError('managed checkpoint prune escaped its ring')
            with checkpoint_access(source, removing=True):
                if self.boundary() != expected_boundary:
                    return WorkResult(
                        source, 'changed', 'managed checkpoint boundary changed during retention'
                    )
                _manifest, digest = load_manifest(source)
                if digest != entry.manifest_digest:
                    return WorkResult(source, 'changed', 'checkpoint changed during retention')
                return self._detach(source, entry.checkpoint_id)
        except CheckpointInUse:
            return WorkResult(source, 'deferred', 'checkpoint has an active reader or restore plan')
        except LockHeldError:
            return WorkResult(source, 'deferred', 'checkpoint work allocation is busy')
        except (OSError, CheckpointError, WorkError) as exc:
            return WorkResult(source, 'failed', str(exc))

    def _detach(self, source, checkpoint_id):
        from daecore.testing.crashpoints import crashpoint

        area = WorkArea.for_publication(self.home, source)
        with area.allocate(
            'checkpoint-prune',
            reason='outside the managed checkpoint recovery ring',
            reference=checkpoint_id,
            timeout=0,
        ) as work:
            while_busy(partial(os.replace, source, work.payload))
            crashpoint('checkpoint-prune-detached')
        return work.cleanup
