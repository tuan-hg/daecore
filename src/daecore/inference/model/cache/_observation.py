"""Read-only model inventory and bounded artifact evidence."""
from __future__ import annotations

import contextlib
import stat
import time
from pathlib import Path, PurePosixPath

from daecore import file_probe, paths

from ._leases import (
    _protection_state,
)
from ._records import (
    _bundle_metadata_notices,
    _bundle_record,
    _parse_lease,
)
from ._storage import (
    _bundle_dirs,
    _inode_key,
    _old_enough,
    _owned_partial_bundle,
    _staging_dirs,
    _tree_size,
)
from ._types import (
    MODEL_CACHE_GRACE_SECONDS,
    BundleRecord,
    CacheInventory,
    RuntimeTargets,
)


def _inventory(now: float, grace: float, runtime_targets: RuntimeTargets) -> CacheInventory:
    from daecore.inference.model.blob_store import (
        iter_blob_paths,
        iter_blob_residue_paths,
    )

    protected, ownership_blockers = _protection_state(runtime_targets, now=now, grace=grace)
    bundle_dirs = _bundle_dirs()
    blockers = (*ownership_blockers, *_bundle_metadata_notices(bundle_dirs))
    records: list[BundleRecord] = []
    partial = 0
    logical = 0
    unique: dict[tuple[object, ...], int] = {}
    eligible = 0
    for path in bundle_dirs:
        record = _bundle_record(path)
        if record is None:
            partial += 1
            if (
                not ownership_blockers
                and _owned_partial_bundle(path)
                and _old_enough(path, now, grace)
            ):
                eligible += _tree_size(path)
            continue
        records.append(record)
        size = sum(item.bytes for item in record.artifacts)
        logical += size
        for item in record.artifacts:
            target = record.path.joinpath(*PurePosixPath(item.path).parts)
            unique.setdefault(_inode_key(target), item.bytes)
        if (
            not ownership_blockers
            and path.resolve() not in protected
            and record.source is not None
            and _old_enough(path, now, grace)
        ):
            eligible += size
    staging = sum(_tree_size(path) for path, _dest in _staging_dirs())
    blob_bytes = 0
    for path in iter_blob_paths():
        with contextlib.suppress(OSError):
            blob_bytes += path.stat().st_size
    for path, _digest in iter_blob_residue_paths():
        with contextlib.suppress(OSError):
            blob_bytes += path.stat().st_size
    unique_bytes = sum(unique.values())
    return CacheInventory(
        managed_bundles=len(records),
        protected_bundles=sum(1 for row in records if row.path.resolve() in protected),
        partial_bundles=partial,
        logical_bundle_bytes=logical,
        unique_bundle_bytes=unique_bytes,
        hardlink_savings_bytes=max(0, logical - unique_bytes),
        blob_bytes=blob_bytes,
        staging_bytes=staging,
        eligible_bundle_bytes=eligible,
        blockers=tuple(dict.fromkeys(blockers)),
    )


def inspect_model_cache(
    *,
    runtime_targets: RuntimeTargets,
    now: float | None = None,
    grace_seconds: float = MODEL_CACHE_GRACE_SECONDS,
) -> CacheInventory:
    """Read-only cache accounting; hashes no model payloads."""
    return _inventory(time.time() if now is None else now, grace_seconds, runtime_targets)


def observe_model_artifacts(budget):
    """Bounded metadata evidence; no payload hashes, lock creation or collection."""
    from daecore.artifact_observation import ArtifactObservation, ArtifactVerification
    from daecore.inference.model.assets import BUNDLE_SENTINEL

    leases: dict[Path, list[tuple[str, str]]] = {}
    for lease_path in budget.children(paths.models_home() / 'leases'):
        if lease_path.suffix != '.json':
            continue
        try:
            parsed = _parse_lease(lease_path, metadata=budget.read_json(lease_path))
            if parsed is None:
                raise ValueError('model lease metadata is invalid')
            runtime, bundles = parsed.runtime_path, parsed.bundles
            for bundle, digest in bundles:
                leases.setdefault(bundle, []).append((str(runtime), digest))
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            budget.note(f'{lease_path}: {exc}')
    for bundle in budget.children(paths.models_home() / 'managed'):
        for path in budget.children(bundle):
            if path.name.endswith('.stage.lock'):
                continue  # preparation coordination, not a bundle
            budget.check()
            record = None
            error = None
            try:
                info = path.lstat()
                if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    raise ValueError('model bundle is linked or not a directory')
                record = _bundle_record(path, metadata=budget.read_json(path / BUNDLE_SENTINEL))
                if record is None:
                    raise ValueError('model bundle metadata is incomplete or unsupported')
            except (OSError, ValueError, TypeError, RecursionError) as exc:
                error = str(exc)[:4096]
            owners = leases.get(path.absolute(), ())
            matches = tuple(runtime for runtime, digest in owners
                            if record is not None and digest == record.manifest_sha256)
            mismatch = bool(owners) and len(matches) != len(owners)
            source_unknown = record is not None and record.source is None
            yield ArtifactObservation(
                path=str(path.absolute()), owner='models', purpose='Model serving bundle',
                role='leased_model' if matches else 'retained_model',
                identity=record.manifest_sha256 if record is not None else str(path.absolute()),
                version=record.revision if record is not None else None,
                compatibility='supported' if record is not None else 'unknown',
                compatibility_reason='Current bundle metadata is supported; model execution is not checked here.'
                if record is not None else error,
                verification=ArtifactVerification.metadata('Bundle manifest structure and recorded runtime lease identities.')
                if record is not None else ArtifactVerification(),
                retention_reason=('Recorded model leases: ' + '; '.join(matches))[:4096] if matches else
                'The model owner must recheck runtime leases, age and active preparation before removal.',
                cleanup='protected' if matches or error or mismatch or source_unknown else 'unknown',
                blockers=tuple(reason for reason in (error,
                    'A runtime lease names different bundle bytes.' if mismatch else None,
                    'No pinned download source is recorded; serving and repair copies are retained.' if source_unknown else None,
                ) if reason),
                next_action='Preserve these bytes until a dependable repair source is established.' if source_unknown else
                'Keep while a recorded environment needs these bytes. Repair may require downloading the pinned source again.',
            )
    for name, purpose in (('blobs', 'Model download and repair cache'), ('staging', 'Unfinished model preparation')):
        path = paths.models_home() / name
        if file_probe.path_exists(path):
            yield ArtifactObservation(
                path=str(path.absolute()), owner='models', purpose=purpose, role='cache' if name == 'blobs' else 'staging',
                identity=str(path.absolute()), compatibility_reason='Individual cached artifacts have not been verified.',
                retention_reason='Active or unfinished preparation and uncertain ownership protect repair input.',
                cleanup='retained', next_action='Verified independent serving copies allow optional cache removal. Repair may need network; source availability is not checked here.',
            )
