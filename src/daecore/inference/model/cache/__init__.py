"""Managed-model cache ownership, runtime leases, inventory, and collection.

The serving interface remains a complete revision-addressed bundle directory.
This module owns everything around its lifetime:

* each runtime records the exact bundle manifests it can serve;
* every live runtime sharing the model home contributes to the protected set;
* collection removes only old Daecore-owned bundles outside that set;
* optional blobs can retire after independent serving bytes and their pinned
  repair source are proved, once active and unfinished preparation end; and
* read-only inventory reports logical bytes, hard-link reuse, resume scratch,
  and why collection is blocked.

A live runtime with no valid lease blocks bundle collection. Every runtime
that shares the model home must publish exact ownership before collection can
prove a complete bundle is unused."""
from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path

from daecore import file_probe, paths
from daecore._atomic_file import atomic_write_bytes

from ._collection import (
    collect_model_artifacts as collect_model_artifacts,
)
from ._collection import (
    collect_model_cache as collect_model_cache,
)
from ._leases import (
    _read_lease,
)
from ._observation import (
    inspect_model_cache as inspect_model_cache,
)
from ._observation import (
    observe_model_artifacts as observe_model_artifacts,
)
from ._records import (
    _LEASE_SCHEMA,
    _absence_path,
    _bundle_record,
    _canonical_bytes,
    _lease_path,
    _managed_relative,
    _parse_lease,
    _read_absence,
    _runtime_path,
    _self_seal,
    _verify_self_seal,
)
from ._storage import (
    _append_audit,
    _cache_guard,
    _safe_file_remove,
)
from ._storage import (
    cache_lock_path as cache_lock_path,
)
from ._types import (
    MODEL_CACHE_GRACE_SECONDS as MODEL_CACHE_GRACE_SECONDS,
)
from ._types import (
    BundleArtifact as BundleArtifact,
)
from ._types import (
    BundleRecord as BundleRecord,
)
from ._types import (
    CacheCollectionReport as CacheCollectionReport,
)
from ._types import (
    CacheInventory as CacheInventory,
)
from ._types import (
    ModelCacheScanError as ModelCacheScanError,
)
from ._types import (
    RemovalRecorder as RemovalRecorder,
)
from ._types import (
    RuntimeTargets as RuntimeTargets,
)

# A load renews its environment's lease at most this often; the renewal keeps
# an environment outside the managed runtime folder from lapsing while in use.
_LEASE_RENEWAL_SECONDS = 86400.0


def _clear_lease_absence(target: Path) -> None:
    absence = _absence_path(target)
    try:
        absence.unlink(missing_ok=True)
    except OSError as exc:
        raise RuntimeError(f'could not clear stale model-runtime absence record: {absence}') from exc


def _publish_runtime_lease(subject: Path, rows: list[dict[str, str]]) -> Path:
    """Publish under the cache guard shared by lease changes and collection."""
    from daecore import __version__

    target = _lease_path(subject)
    payload = _self_seal({
        'schema': _LEASE_SCHEMA, 'runtime_path': str(subject),
        'runtime_version': str(__version__), 'recorded_at': time.time(), 'bundles': rows,
    })
    target.parent.mkdir(parents=True, exist_ok=True)
    _clear_lease_absence(target)
    if not atomic_write_bytes(target, _canonical_bytes(payload)):
        raise RuntimeError(f'could not publish model runtime lease: {target}')
    return target


def plan_runtime_lease_copies(copy, target: Path, runtimes: Iterable[Path]) -> tuple[dict, ...]:
    """Describe new leases for copied runtimes without dropping their old users.

    The relocation journal binds these exact new files before publication.
    No existing destination lease is overwritten, including another owner's
    record for a path that happens to be unused at this moment.
    """
    from daecore import runtime_use
    from daecore.file_read import read_bounded_regular

    source = copy.source
    if not file_probe.path_exists(paths.models_home() / 'leases'):
        return ()
    result = []
    with _cache_guard():
        for runtime in runtimes:
            original = _lease_path(runtime)
            if not file_probe.path_exists(original):
                continue  # Missing ownership remains missing; relocation invents no readiness.
            raw = read_bounded_regular(original, max_bytes=1024 * 1024)
            parsed = _parse_lease(original, metadata=json.loads(raw))
            if parsed is None or parsed[0] != runtime.resolve():
                raise ModelCacheScanError(f'runtime model ownership is unreadable: {original}')
            destination_runtime = target / runtime.relative_to(source)
            staged = copy.destination / runtime.relative_to(source)
            copy.copied_identity((runtime.relative_to(source) / runtime_use.RUNTIME_USE_RECORD).as_posix())
            enrollment = runtime_use.runtime_use_record(staged)
            destination = _lease_path(destination_runtime)
            if file_probe.path_exists(destination, follow_symlinks=False):
                raise ModelCacheScanError(f'the relocated runtime already has model ownership: {destination}')
            material = _verify_self_seal(json.loads(raw))
            body = _canonical_bytes(_self_seal({**material, 'runtime_path': str(destination_runtime.resolve())}))
            result.append({'runtime': str(destination_runtime), 'path': str(destination),
                           'body': body.decode('utf-8'), 'runtime_id': enrollment['id'],
                           'runtime_identity': list(runtime_use.runtime_directory_identity(staged))})
    return tuple(result)


def apply_runtime_lease_copies(records: Iterable[dict], *, target: Path) -> None:
    """Publish journal-bound external leases for exact copied runtime owners.

    Rollback preserves these leases while the retained runtimes may be in use.
    The runtime retirement owner eventually releases them under exclusive use.
    """
    from daecore import runtime_use
    from daecore._atomic_file import publish_bytes
    from daecore.file_read import read_bounded_regular

    with _cache_guard():
        planned = []
        for record in records:
            if not isinstance(record, dict) or set(record) != {'runtime', 'path', 'body', 'runtime_id', 'runtime_identity'}:
                raise ModelCacheScanError('relocation model ownership record is invalid')
            runtime, path = Path(record['runtime']), Path(record['path'])
            if (runtime.parent != target / 'runtime' or not runtime.name.startswith('daecore-')
                    or path != _lease_path(runtime)):
                raise ModelCacheScanError('relocation model ownership is outside its exact owner')
            enrollment = runtime_use.runtime_use_record(runtime)
            if (list(runtime_use.runtime_directory_identity(runtime)) != record['runtime_identity']
                    or enrollment is None or enrollment['id'] != record['runtime_id']):
                raise ModelCacheScanError('the relocated runtime was replaced before model ownership publication')
            raw = record['body'].encode('utf-8')
            parsed = _parse_lease(path, metadata=json.loads(raw))
            if parsed is None or parsed[0] != runtime.resolve():
                raise ModelCacheScanError('relocation model ownership payload is invalid')
            try:
                current = read_bounded_regular(path, max_bytes=1024 * 1024)
            except FileNotFoundError:
                planned.append((path, raw))
            else:
                if current != raw:
                    raise ModelCacheScanError(f'relocated model ownership changed: {path}')
        for path, raw in planned:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not publish_bytes(path, raw, overwrite=False):
                raise ModelCacheScanError(f'relocated model ownership was not published: {path}') from None


def plan_runtime_lease_moves(source: Path, target: Path, runtimes: Iterable[Path]) -> tuple[dict, ...]:
    """Describe each runtime's lease as it must read once the home is renamed from ``source`` to ``target``.

    A rename keeps the runtimes themselves, so each lease moves to its runtime's new path
    instead of being copied beside the old one. Paths are given as they will be after the
    rename, because a model cache kept inside the home moves with it.
    """
    from daecore.file_read import read_bounded_regular

    def renamed(path: Path) -> Path:
        return target / path.relative_to(source) if path.is_relative_to(source) else path

    if not file_probe.path_exists(paths.models_home() / 'leases'):
        return ()
    result = []
    with _cache_guard():
        for runtime in runtimes:
            original = _lease_path(runtime)
            if not file_probe.path_exists(original):
                continue  # Missing ownership remains missing; a move invents no readiness.
            raw = read_bounded_regular(original, max_bytes=1024 * 1024)
            parsed = _parse_lease(original, metadata=json.loads(raw))
            if parsed is None or parsed[0] != runtime.resolve():
                raise ModelCacheScanError(f'runtime model ownership is unreadable: {original}')
            moved = target / runtime.relative_to(source)
            material = _verify_self_seal(json.loads(raw))
            body = _canonical_bytes(_self_seal({**material, 'runtime_path': str(moved.resolve())}))
            result.append({'runtime': str(moved), 'old': str(renamed(original)),
                           'path': str(renamed(_lease_path(moved))), 'body': body.decode('utf-8')})
    return tuple(result)


def apply_runtime_lease_moves(records: Iterable[dict]) -> None:
    """Move each renamed runtime's lease to the runtime's new path; repeating it changes nothing."""
    from daecore._atomic_file import publish_bytes
    from daecore.file_read import read_bounded_regular

    with _cache_guard():
        for record in records:
            if not isinstance(record, dict) or set(record) != {'runtime', 'old', 'path', 'body'}:
                raise ModelCacheScanError('relocation model ownership record is invalid')
            runtime, old, path = Path(record['runtime']), Path(record['old']), Path(record['path'])
            if (runtime.parent.name != 'runtime' or not runtime.name.startswith('daecore-')
                    or path != _lease_path(runtime) or old.parent != path.parent):
                raise ModelCacheScanError('relocation model ownership is outside its exact owner')
            raw = record['body'].encode('utf-8')
            parsed = _parse_lease(path, metadata=json.loads(raw))
            if parsed is None or parsed[0] != runtime.resolve():
                raise ModelCacheScanError('relocation model ownership payload is invalid')
            try:
                current = read_bounded_regular(path, max_bytes=1024 * 1024)
            except FileNotFoundError:
                path.parent.mkdir(parents=True, exist_ok=True)
                if not publish_bytes(path, raw, overwrite=False):
                    raise ModelCacheScanError(f'moved model ownership was not published: {path}') from None
            else:
                if current != raw:
                    raise ModelCacheScanError(f'moved model ownership changed: {path}')
            old.unlink(missing_ok=True)


def release_runtime_bundle_family(bundle: str, *, runtime_path: Path | str | None = None) -> bool:
    """Release only this runtime's selected model family, preserving all other owners."""
    subject = _runtime_path(runtime_path)
    with _cache_guard():
        existing = _read_lease(subject)
        if existing is None:
            return False
        retained = [{'path': _managed_relative(path), 'manifest_sha256': manifest}
                    for path, manifest in existing if path.parent.name != bundle]
        if len(retained) != len(existing):
            _publish_runtime_lease(subject, retained)
    return True


def release_retired_runtime_lease(runtime_path: Path, *, detached: Path, pin) -> None:
    """Release the exact runtime's lease through its held retirement outcome.

    A missing directory alone is not proof. The runtime owner must still hold
    exclusive process admission over the exact directory in its disposal job.
    Failure leaves that job pending so restart can retry before discarding it.
    """
    from daecore import runtime_use
    from daecore.inference.model.assets import read_only_model_home

    subject = _runtime_path(runtime_path)
    if (not pin.exclusive or pin.handle is None or not runtime_use.is_managed_runtime_location(subject)
            or runtime_use.is_managed_runtime_location(detached)
            or runtime_use.runtime_directory_identity(detached) != pin.identity):
        raise OSError('model lease release requires the exact detached runtime and its exclusive process pin')

    def replaced():
        try:
            identity = runtime_use.runtime_directory_identity(subject)
        except FileNotFoundError:
            return False
        if identity == pin.identity:
            raise OSError('the detached runtime remains reachable at its original path')
        # A later installation can reuse the old pathname. Preserve its model
        # lease while allowing disposal of the unrelated detached directory.
        return True

    if replaced():
        return
    target = _lease_path(subject)
    if not file_probe.path_exists(target, follow_symlinks=False):
        return
    if read_only_model_home():
        raise OSError('model home is read-only; retired runtime lease remains retained')
    try:
        with _cache_guard(timeout=0.0):
            if replaced():
                return
            if not file_probe.path_exists(target, follow_symlinks=False):
                return
            if _read_lease(subject) is None:
                raise OSError(f'retired runtime model lease is invalid or unreadable: {target}')
            absence = _absence_path(target)
            if file_probe.path_exists(absence, follow_symlinks=False):
                _read_absence(absence, subject)
                _safe_file_remove(absence, allowed_root=target.parent)
            size = _safe_file_remove(target, allowed_root=target.parent)
            _append_audit('model_runtime_lease', target, size, 'owned runtime retired after its process dependencies ended')
    except (ValueError, RuntimeError) as exc:
        raise OSError(str(exc)) from exc


def record_runtime_lease(
    bundles,
    *,
    runtime_path: Path | str | None = None,
    preserve_existing: bool = False,
    lock_timeout: float | None = None,
) -> Path:
    """Atomically bind this runtime to exact, already-ready bundle manifests.

    A degraded prepare can prove only the roles it reached. In that case
    ``preserve_existing`` carries forward still-present entries from this
    runtime's prior valid lease so a transient provider or probe fault cannot
    make the collector delete bytes the running process may still serve.
    """
    from daecore.inference.model.assets import bundle_ready

    subject = _runtime_path(runtime_path)
    requested = tuple(bundles)
    target = _lease_path(subject)
    with _cache_guard(timeout=lock_timeout):
        # Readiness and ownership metadata are proved while holding the same
        # guard that serializes collection. A collector cannot delete a bundle
        # in the gap between proof and publication.
        rows_by_path: dict[str, str] = {}
        for bundle in requested:
            if not bundle_ready(bundle):
                raise RuntimeError(
                    f"cannot lease an unverified model bundle: {bundle.dir()}"
                )
            record = _bundle_record(bundle.dir())
            if record is None:
                raise RuntimeError(
                    "cannot lease a model bundle without current ownership "
                    f"metadata: {bundle.dir()}"
                )
            rows_by_path[_managed_relative(record.path)] = record.manifest_sha256
        existing = _read_lease(subject)
        if preserve_existing:
            # An invalid prior record contains no trustworthy ownership to
            # preserve. Replace it with the exact ready set proved above so a
            # degraded CPU-only host has a real repair path.
            if existing is not None:
                for bundle_path, manifest in existing:
                    record = _bundle_record(bundle_path)
                    if record is None or record.manifest_sha256.lower() != manifest:
                        continue
                    rows_by_path.setdefault(_managed_relative(record.path), manifest)
        rows = [
            {"path": path, "manifest_sha256": rows_by_path[path]}
            for path in sorted(rows_by_path)
        ]
        if existing is not None and {
            _managed_relative(path): manifest for path, manifest in existing
        } == rows_by_path:
            # An unchanged lease is republished once a day so its recorded
            # time shows the environment still loads models.
            current = _parse_lease(target)
            if current is not None and time.time() - current.recorded_at < _LEASE_RENEWAL_SECONDS:
                _clear_lease_absence(target)
                return target
        _publish_runtime_lease(subject, rows)
    return target


def record_runtime_bundle(
    bundle,
    *,
    runtime_path: Path | str | None = None,
    wait: bool = True,
) -> Path:
    """Add one successfully staged/loaded bundle to this runtime's lease.

    The update is additive and runs only after the bundle's stage lock has
    released. This keeps the lock order cache -> stage everywhere while making
    the runtime that can actually serve the bytes publish their ownership.
    Deadline-bound serving callers use ``wait=False`` and degrade quickly when
    maintenance briefly owns the cache guard.
    """

    return record_runtime_lease(
        (bundle,),
        runtime_path=runtime_path,
        preserve_existing=True,
        lock_timeout=None if wait else 0.0,
    )


__all__ = [
    "cache_lock_path",
    "plan_runtime_lease_copies",
    "plan_runtime_lease_moves",
    "apply_runtime_lease_copies",
    "apply_runtime_lease_moves",
    "CacheCollectionReport",
    "CacheInventory",
    "MODEL_CACHE_GRACE_SECONDS",
    "collect_model_cache",
    "collect_model_artifacts",
    "inspect_model_cache",
    "observe_model_artifacts",
    "record_runtime_bundle",
    "record_runtime_lease",
    "release_runtime_bundle_family",
    "release_retired_runtime_lease",
]
