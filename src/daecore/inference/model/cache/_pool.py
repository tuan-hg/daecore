"""Optional repair-copy retirement under preparation and blob locks."""
from __future__ import annotations

import contextlib
import stat
from pathlib import Path, PurePosixPath

from daecore import exception_text

from ._records import (
    _bundle_metadata_notices,
    _bundle_record,
)
from ._storage import (
    _bundle_dirs,
    _old_enough,
    _staging_dirs,
)
from ._types import (
    BundleRecord,
    CacheCollectionReport,
    ModelCacheScanError,
    RemovalRecorder,
)


def _serving_copy_blocker(record: BundleRecord) -> str | None:
    """Prove a complete independent copy before dropping its optional pool name."""
    from daecore.inference.model._file_identity import file_stamp
    from daecore.inference.model.assets import ArtifactFile, verify_artifacts

    if record.source is None:
        return f'no pinned download source is recorded for {record.path}; repair cache retained'
    try:
        before = []
        for item in record.artifacts:
            target = record.path.joinpath(*PurePosixPath(item.path).parts)
            for parent in (target, *target.parents):
                info = parent.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    return f'serving storage is linked: {target}; repair cache retained'
                if parent == target and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
                    return f'serving bytes do not have independent storage: {target}; repair cache retained'
                if parent == record.path:
                    break
            before.append(file_stamp(target))
        # This is installed-byte verification only. Do not recalculate the
        # registered manifest identity from these local proof inputs.
        artifacts = tuple(ArtifactFile(item.path, item.path, item.sha256, item.bytes) for item in record.artifacts)
        if not verify_artifacts(record.path, artifacts):
            return f'serving bytes failed verification: {record.path}; repair cache retained'
        after = [file_stamp(record.path.joinpath(*PurePosixPath(item.path).parts)) for item in record.artifacts]
        if before != after or _bundle_record(record.path) != record:
            return f'serving files or their metadata changed: {record.path}; repair cache retained'
    except (OSError, ValueError) as exc:
        return f'serving copy could not be verified: {record.path}: {exception_text.reason(exc)}'
    return None


class _PoolCollection:
    """Prove dependencies once, then retire candidates under their stripe lock."""

    def __init__(self, now, grace, record_removal, references, blockers):
        self.now, self.grace = now, grace
        self.record_removal = record_removal
        self.references = references
        self.blockers = blockers
        self.proofs: dict[Path, str | None] = {}
        self.deleted = self.removed = self.skipped = 0
        self.errors: list[str] = []

    def collect_entry(self, kind, path, digest):
        if kind == 'blob' and digest in self.references:
            reasons = []
            for record in self.references[digest]:
                if record.path not in self.proofs:
                    self.proofs[record.path] = _serving_copy_blocker(record)
                reason = self.proofs[record.path]
                if reason is not None:
                    reasons.append(reason)
            if reasons:
                self.blockers.extend(reasons)
                self.skipped += 1
                return
        if kind == 'residue' and not _old_enough(path, self.now, self.grace):
            self.skipped += 1
            return
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise OSError('model pool entry changed or is linked')
            path.unlink()
            self.deleted += 1
            self.removed += info.st_size
            self.record_removal('model_blob' if kind == 'blob' else 'model_blob_residue', path, info.st_size,
                          'optional pool name removed; serving and repair dependencies are satisfied'
                          if kind == 'blob' else 'interrupted blob publication exceeded grace')
        except FileNotFoundError:
            return
        except Exception as exc:  # noqa: BLE001 - retain one candidate without starving others
            self.skipped += 1
            self.errors.append(f'{path}: {exception_text.reason(exc)}')

    def collect_stripe(self, stripe, rows):
        from daecore.inference.model.blob_store import blob_guard

        try:
            # Collection never waits behind a materializer or publisher.
            with blob_guard(rows[0][2], wait=False):
                for kind, path, digest in rows:
                    self.collect_entry(kind, path, digest)


        except Exception as exc:  # noqa: BLE001 - independent candidates must still progress
            self.skipped += len(rows)
            self.errors.append(f'blob lock stripe {stripe}: {exception_text.reason(exc)}')

    def report(self):
        return CacheCollectionReport(deleted_blobs=self.deleted, blob_bytes_removed=self.removed, skipped=self.skipped,
                                     blockers=tuple(dict.fromkeys(self.blockers)), errors=tuple(self.errors))


def _collect_pool_locked(*, now, grace, only_digests, record_removal):
    from daecore.inference.model.blob_store import iter_blob_paths, iter_blob_residue_paths

    blockers: list[str] = []
    try:
        # A failed operation keeps its resume inputs even after its process
        # exits. The existing staging owner must finish or release them.
        unfinished = _staging_dirs()
        if unfinished:
            return CacheCollectionReport(blockers=tuple(
                f'unfinished model preparation retains repair input: {path}' for path, _dest in unfinished
            ))
        remaining = _bundle_dirs()
        blockers.extend(_bundle_metadata_notices(remaining))
        references: dict[str, list[BundleRecord]] = {}
        for path in remaining:
            record = _bundle_record(path)
            if record is None:
                # An unsupported bundle may depend on the pool in a way
                # this protocol cannot describe. No old-format reader or
                # assumption about historical hardlinks can prove release.
                return CacheCollectionReport(blockers=tuple(blockers))
            for item in record.artifacts:
                references.setdefault(item.sha256, []).append(record)
        candidates = [('blob', path, path.name) for path in iter_blob_paths()
                      if only_digests is None or path.name in only_digests]
        candidates.extend(('residue', path, digest) for path, digest in iter_blob_residue_paths()
                          if _old_enough(path, now, grace) and (only_digests is None or digest in only_digests))
    except (ModelCacheScanError, OSError) as exc:
        message = f'model blob store could not be read: {exc}'
        return CacheCollectionReport(blockers=(message,), errors=(message,))
    result = _PoolCollection(now, grace, record_removal, references, blockers)
    stripes: dict[str, list[tuple[str, Path, str]]] = {}
    for candidate in candidates:
        stripes.setdefault(candidate[2][:2], []).append(candidate)
    for stripe, rows in sorted(stripes.items()):
        result.collect_stripe(stripe, rows)
    return result.report()


def _collect_pool(*, now: float, grace: float, only_digests: set[str] | None,
                  record_removal: RemovalRecorder) -> CacheCollectionReport:
    """Release reproducible optional copies outside all preparation lifetimes."""
    from daecore._exclusive_lock import LockHeldError
    from daecore.inference.model.blob_store import pool_guard

    with contextlib.ExitStack() as held:
        try:
            held.enter_context(pool_guard(exclusive=True))
        except LockHeldError:
            return CacheCollectionReport(skipped=1, blockers=('model preparation is using the download cache',))
        except OSError as exc:
            return CacheCollectionReport(blockers=(f'model pool ownership could not be acquired: {exc}',), errors=(str(exc),))
        return _collect_pool_locked(now=now, grace=grace, only_digests=only_digests, record_removal=record_removal)
