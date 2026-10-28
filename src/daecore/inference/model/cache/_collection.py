"""Ordered collection of leases, bundles, staging and optional copies."""
from __future__ import annotations

import contextlib
import time

from daecore import exception_text, file_probe, paths

from ._leases import (
    _protection_state,
    _reconcile_absent_leases,
)
from ._pool import (
    _collect_pool,
)
from ._records import (
    _bundle_record,
)
from ._storage import (
    _append_audit,
    _bundle_dirs,
    _cache_guard,
    _gc_dirs,
    _lease_files,
    _old_enough,
    _owned_partial_bundle,
    _safe_tree_remove,
    _staging_dirs,
)
from ._types import (
    MODEL_CACHE_GRACE_SECONDS,
    CacheCollectionReport,
    ModelCacheScanError,
    RemovalRecorder,
    RuntimeTargets,
)


class _CacheCollection:
    """One collection pass, with ownership held through managed-file removal."""

    def __init__(self, current_time, grace_seconds, only_bundles, record_removal):
        self.current_time = current_time
        self.grace_seconds = grace_seconds
        self.only_bundles = only_bundles
        self.record_removal = record_removal
        self.deleted_bundles = self.deleted_staging = self.deleted_blobs = self.deleted_leases = self.skipped = 0
        self.bundle_bytes = self.staging_bytes = self.blob_bytes = self.lease_bytes = 0
        self.report_blockers: list[str] = []
        self.errors: list[str] = []
        self.released_digests: set[str] = set()

    def collect_managed(self, runtime_targets):
        # Publication and complete-bundle removal use one ownership snapshot.
        # Staging and pool copies are handled after this global guard releases.
        with contextlib.ExitStack() as held:
            try:
                held.enter_context(_cache_guard(timeout=0.0))
            except TimeoutError as exc:
                return CacheCollectionReport(blockers=(str(exc),))
            try:
                lease_files = _lease_files()
                gc_dirs = _gc_dirs()
                bundle_dirs = _bundle_dirs()
            except ModelCacheScanError as exc:
                message = str(exc)
                return CacheCollectionReport(
                    blockers=(message,),
                    errors=(message,),
                )
            lease_grace = MODEL_CACHE_GRACE_SECONDS if self.only_bundles is not None else self.grace_seconds
            (
                lease_deleted,
                lease_removed,
                lease_skipped,
                self.absence_blockers,
                absence_errors,
            ) = _reconcile_absent_leases(
                lease_files,
                now=self.current_time,
                grace=lease_grace,
                record_removal=self.record_removal,
                runtime_targets=runtime_targets,
            )
            self.deleted_leases += lease_deleted
            self.lease_bytes += lease_removed
            self.skipped += lease_skipped
            self.report_blockers.extend(self.absence_blockers)
            self.errors.extend(absence_errors)
            protected, self.ownership_blockers = _protection_state(runtime_targets, now=self.current_time, grace=lease_grace)
            self.report_blockers.extend(self.ownership_blockers)
            for residue in gc_dirs:
                self.collect_residue(residue)


            if not self.ownership_blockers and not self.absence_blockers:
                for path in bundle_dirs:
                    self.collect_bundle(path, protected)

    def collect_residue(self, residue):
        if self.only_bundles is not None and residue.parent.name not in self.only_bundles:
            return
        if not _old_enough(residue, self.current_time, self.grace_seconds):
            return
        try:
            removed = _safe_tree_remove(
                residue, allowed_root=paths.models_home() / "managed"
            )
            self.deleted_staging += 1
            self.staging_bytes += removed
            self.record_removal(
                "model_gc_residue",
                residue,
                removed,
                "interrupted rename-first collection exceeded grace",
            )
        except Exception as exc:  # noqa: BLE001 - one residue failing is counted and reported
            self.skipped += 1
            self.errors.append(f"{residue}: {exception_text.reason(exc)}")

    def collect_bundle(self, path, protected):
        from daecore.inference.model.assets import ModelStageBusy, model_stage_lock

        if self.only_bundles is not None and path.parent.name not in self.only_bundles:
            return
        record = _bundle_record(path)
        if path.resolve() in protected:
            return
        if record is not None and record.source is None:
            return
        if record is None and not _owned_partial_bundle(path):
            return
        if not _old_enough(path, self.current_time, self.grace_seconds):
            return
        try:
            with model_stage_lock(path, wait=False):
                removed = _safe_tree_remove(
                    path, allowed_root=paths.models_home() / "managed"
                )
            self.deleted_bundles += 1
            self.bundle_bytes += removed
            if record is not None:
                self.released_digests.update(artifact.sha256 for artifact in record.artifacts)
            self.record_removal(
                "model_bundle",
                path,
                removed,
                "outside every valid live-runtime lease after grace",
            )
        except ModelStageBusy:
            self.skipped += 1
        except Exception as exc:  # noqa: BLE001 - retain and return
            self.skipped += 1
            self.errors.append(f"{path}: {exception_text.reason(exc)}")

    def collect_staging(self, staging, destination):
        from daecore.inference.model.assets import ModelStageBusy, model_stage_lock

        if self.only_bundles is not None and destination.parent.name not in self.only_bundles:
            return
        if not _old_enough(staging, self.current_time, self.grace_seconds):
            return
        try:
            with model_stage_lock(destination, wait=False):
                if not _old_enough(staging, self.current_time, self.grace_seconds):
                    self.skipped += 1
                    return
                removed = _safe_tree_remove(
                    staging, allowed_root=paths.models_home() / "managed"
                )
            self.deleted_staging += 1
            self.staging_bytes += removed
            self.record_removal(
                "model_staging",
                staging,
                removed,
                "inactive resumable transfer exceeded grace",
            )
        except ModelStageBusy:
            self.skipped += 1
        except Exception as exc:  # noqa: BLE001 - retain and return
            self.skipped += 1
            self.errors.append(f"{staging}: {exception_text.reason(exc)}")

    def run(self, runtime_targets):
        early = self.collect_managed(runtime_targets)
        if early is not None:
            return early

        try:
            staging_dirs = _staging_dirs()
        except ModelCacheScanError as exc:
            self.errors.append(str(exc))
            staging_dirs = []
        for staging, destination in staging_dirs:
            self.collect_staging(staging, destination)


        pool = (CacheCollectionReport() if self.ownership_blockers or self.absence_blockers else
                _collect_pool(now=self.current_time, grace=self.grace_seconds,
                              only_digests=self.released_digests if self.only_bundles is not None else None,
                              record_removal=self.record_removal))
        self.deleted_blobs += pool.deleted_blobs
        self.blob_bytes += pool.blob_bytes_removed
        self.skipped += pool.skipped
        self.report_blockers.extend(pool.blockers)
        self.errors.extend(pool.errors)

        return CacheCollectionReport(
            deleted_bundles=self.deleted_bundles,
            deleted_staging=self.deleted_staging,
            deleted_blobs=self.deleted_blobs,
            deleted_leases=self.deleted_leases,
            skipped=self.skipped,
            bundle_bytes_removed=self.bundle_bytes,
            staging_bytes_removed=self.staging_bytes,
            blob_bytes_removed=self.blob_bytes,
            lease_bytes_removed=self.lease_bytes,
            blockers=tuple(dict.fromkeys(self.report_blockers)),
            errors=tuple(self.errors),
        )


def collect_model_cache(
    *,
    runtime_targets: RuntimeTargets,
    now: float | None = None,
    grace_seconds: float = MODEL_CACHE_GRACE_SECONDS,
    only_bundles: frozenset[str] | None = None,
    record_removal: RemovalRecorder | None = None,
) -> CacheCollectionReport:
    """Collect unreferenced bundles, scratch, and redundant optional pool copies.

    Collection is best-effort per candidate.  A runtime-reference ambiguity
    blocks complete-bundle deletion but never turns prepared models into a
    failed state. Every successful deletion produces one removal receipt.
    An outer audited collector can own delivery through ``record_removal``;
    direct callers append to the ordinary content-free prune audit here.
    """
    from daecore.inference.model.assets import read_only_model_home

    record_removal = _append_audit if record_removal is None else record_removal
    if read_only_model_home():
        return CacheCollectionReport(blockers=("model home is read-only",))
    current_time = time.time() if now is None else now
    return _CacheCollection(current_time, grace_seconds, only_bundles, record_removal).run(runtime_targets)


def collect_model_artifacts(*, runtime_targets: RuntimeTargets):
    """Return actual removals to the shared collector's durable audit owner."""
    from daecore.operation_files import WorkResult

    root = paths.models_home()
    if not file_probe.path_exists(root):
        return ()
    outcomes = []

    def record(kind, path, size, reason):
        outcomes.append(WorkResult(path, 'removed', reason, bytes_removed=size, kind=kind))

    try:
        report = collect_model_cache(runtime_targets=runtime_targets, record_removal=record)
    except Exception as exc:  # noqa: BLE001 - retain already-completed removal receipts
        outcomes.append(WorkResult(root, 'failed', exception_text.reason(exc)))
    else:
        errors = set(report.errors)
        outcomes.extend(WorkResult(root, 'failed', reason) for reason in dict.fromkeys(report.errors))
        outcomes.extend(WorkResult(root, 'retained', reason)
                        for reason in dict.fromkeys(report.blockers) if reason not in errors)
        if report.skipped > len(errors):
            outcomes.append(WorkResult(root, 'deferred', 'model artifacts remain busy or protected'))
    return tuple(outcomes)
