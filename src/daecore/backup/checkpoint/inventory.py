"""One read-only checkpoint census, separate from restore and removal authority."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from daecore import file_probe
from daecore.artifact_observation import (
    MAX_ARTIFACT_OBSERVATIONS,
    ArtifactObservation,
    ArtifactVerification,
    ObservationBudget,
)
from daecore.backup.checkpoint.contracts import (
    CHECKPOINT_SCHEMA_VERSION,
    MANIFEST_NAME,
    CheckpointError,
    CheckpointInventoryEntry,
    CheckpointTrigger,
    UnsupportedCheckpointFormat,
    parse_timestamp,
    require_aware,
)
from daecore.backup.checkpoint.verify import authenticate_manifest, load_manifest
from daecore.operation_files.results import WorkResult
from daecore.time_utils import utc_now


@dataclass(frozen=True, slots=True)
class CheckpointCensus:
    entries: tuple[CheckpointInventoryEntry, ...] = ()
    outcomes: tuple[WorkResult, ...] = ()
    artifacts: tuple[ArtifactObservation, ...] = ()
    issues: tuple[str, ...] = ()
    scope_error: str | None = None
    truncated: bool = False

    def require_complete_scope(self) -> None:
        """Isolated unreadable entries do not invalidate a safely bounded ring."""
        if self.scope_error:
            raise CheckpointError(self.scope_error)
        if self.truncated:
            raise CheckpointError('managed checkpoint inventory is incomplete: census budget exhausted')


def recovery_candidates(entries: tuple[CheckpointInventoryEntry, ...], *,
                        now: datetime | None = None) -> tuple[CheckpointInventoryEntry, ...]:
    """Declarations eligible for verification, never proof of content integrity.

    Scheduled coverage excludes expired copies. An explicit restore may still
    select a retained copy; its preview and full verification remain mandatory.
    """
    current = None if now is None else require_aware(now, field='recovery inventory now')
    return tuple(entry for entry in entries if entry.declared_compatible
                 and (current is None or entry.expires_at is None or entry.expires_at > current))


def boundary(root: Path, *, home: Path | None) -> tuple[tuple[int, int], ...] | None:
    paths = (home / 'recovery', root) if home is not None else (root,)
    identities = []
    for path in paths:
        try:
            info = path.lstat()
        except FileNotFoundError:
            return None
        if file_probe.path_is_symlink(path) or getattr(info, 'st_file_attributes', 0) & 0x400 or not file_probe.path_is_dir(path):
            raise CheckpointError('managed checkpoint boundary is linked or not a directory')
        identities.append((info.st_dev, info.st_ino))
    return tuple(identities)


def schema_mismatches(manifest: dict) -> tuple[str, ...]:
    """Current declarations only; matching them is not content verification."""
    from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
    from daecore.schema_versions import ENCRYPTED_META_SCHEMA_VERSION

    differences = []
    meta = manifest['canonical']['meta']
    if meta['included'] and meta['schema_version'] != str(ENCRYPTED_META_SCHEMA_VERSION):
        differences.append(f"its integrity records use format {meta['schema_version']}, "
                           f"this version reads {ENCRYPTED_META_SCHEMA_VERSION}")
    for project in manifest['canonical']['projects']:
        if project['schema_version'] != str(ENCRYPTED_SCHEMA_VERSION):
            differences.append(f"its memory format is {project['schema_version']}, "
                               f"this version reads {ENCRYPTED_SCHEMA_VERSION}")
    return tuple(dict.fromkeys(differences))


def observation(path: Path, manifest: dict, digest: str, *, managed: bool,
                authenticated: bool = True) -> ArtifactObservation:
    """Project manifest declarations, explicitly naming their verification scope."""
    return _artifact(path, digest, version=str(manifest['schema_version']),
                     created_at=manifest['created_at'], managed=managed, mismatches=schema_mismatches(manifest),
                     verification=ArtifactVerification.metadata(
                         'Current manifest structure, digest and authentication only.' if authenticated else
                         'Manifest structure and digest only; authenticity and checkpoint contents are unchecked.',
                     ))


def verified_observation(path: Path, digest: str, *, created_at: str | None, scope: str,
                         managed: bool | None = False) -> ArtifactObservation:
    """Project a completed operation's proof without a post-commit filesystem read."""
    return _artifact(path, digest, version=str(CHECKPOINT_SCHEMA_VERSION), created_at=created_at,
                     managed=managed, mismatches=(),
                     verification=ArtifactVerification('verified', scope, utc_now().isoformat()))


def _artifact(path: Path, digest: str, *, version: str, created_at: str | None, managed: bool | None,
              mismatches: tuple[str, ...], verification: ArtifactVerification) -> ArtifactObservation:
    return ArtifactObservation(
        path=str(path.absolute()), owner='checkpoints', purpose='Canonical memory and history recovery',
        role='managed_backup' if managed else 'explicit_backup' if managed is False else 'restored_checkpoint', identity=digest,
        version=version,
        compatibility='incompatible' if mismatches else 'supported',
        compatibility_reason='; '.join(mismatches) if mismatches else
        'Declared storage schemas match this runtime; restore still verifies the complete checkpoint.',
        verification=verification,
        retention_reason='Managed recovery history; readers and operations may also retain this copy.'
        if managed else 'Operator-created backup; outside automatic retention.' if managed is False else
        'Restore verified this checkpoint; its retention owner still decides its lifetime.',
        cleanup='retained' if managed else 'protected' if managed is False else 'unknown',
        blockers=('This runtime cannot restore the declared storage schemas.',) if mismatches else (),
        next_action='Review this retained backup before choosing a recovery procedure.' if mismatches else
        'Full verification and an explicit restore preview are required before replacing live memory.',
        created_at=created_at,
        # A manifest expiry is not deletion eligibility: pins and the owner's
        # selection must still be checked at the actual cleanup boundary.
    )


def _unreadable(path: Path, reason: str, *, unsupported: bool = False) -> ArtifactObservation:
    return ArtifactObservation(
        path=str(path.absolute()), owner='checkpoints', purpose='Retained recovery artifact',
        role='unknown', identity=str(path.absolute()),
        compatibility='unsupported' if unsupported else 'unknown',
        compatibility_reason=reason[:4096], retention_reason='Ownership or recovery compatibility is not established.',
        cleanup='protected', blockers=(reason[:4096],),
        next_action='Preserve this artifact for an explicit recovery or retirement review.',
    )


def read_managed(root: Path, master_key: bytes | None, *, home: Path | None,
                 seconds: float = 2.0, max_entries: int = 4096, authenticate: bool = True) -> CheckpointCensus:
    """Keep ownership failures distinct from individual unreadable artifacts."""
    entries = []
    outcomes = []
    artifacts = []
    issues = []
    truncated = False
    scope_error = None
    can_authenticate = authenticate and master_key is not None and len(master_key) == 32

    def project(path, *, manifest=None, digest=None, managed=False, reason=None, unsupported=False):
        # An informational projection cannot change the ring's creation or
        # cleanup outcomes, including on oversized or otherwise unshowable data.
        try:
            item = (_unreadable(path, reason, unsupported=unsupported) if reason is not None else
                    observation(path, manifest, digest, managed=managed, authenticated=can_authenticate))
            artifacts.append(item)
        except (ValueError, TypeError, OverflowError) as exc:
            if len(issues) < 32:
                issues.append(f'{path}: artifact detail unavailable ({exc})'[:4096])

    deadline = time.monotonic() + seconds
    try:
        if boundary(root, home=home) is None:
            return CheckpointCensus()
        if authenticate and not can_authenticate:
            scope_error = 'initialized key custody is required to inventory managed checkpoints'
            outcomes.append(WorkResult(root, 'failed', scope_error))
        candidates = []
        with os.scandir(root) as children:
            for count, child in enumerate(children):
                if count >= max_entries or time.monotonic() >= deadline:
                    outcomes.append(WorkResult(root, 'deferred', 'checkpoint inventory budget exhausted'))
                    truncated = True
                    break
                candidates.append(root / child.name)
    except FileNotFoundError:
        return CheckpointCensus()
    except (OSError, CheckpointError) as exc:
        project(root, reason=str(exc))
        return CheckpointCensus(outcomes=(WorkResult(root, 'failed', str(exc)),),
                                artifacts=tuple(artifacts), issues=tuple(issues), scope_error=str(exc))
    for candidate in sorted(candidates):
        if time.monotonic() >= deadline:
            outcomes.append(WorkResult(root, 'deferred', 'checkpoint inventory budget exhausted'))
            truncated = True
            break
        if candidate.name.startswith('.'):
            continue
        try:
            info = candidate.lstat()
            if file_probe.path_is_symlink(candidate) or getattr(info, 'st_file_attributes', 0) & 0x400 or not file_probe.path_is_dir(candidate):
                project(candidate, reason='Checkpoint entry is linked or not a directory.')
                continue
            if not file_probe.path_is_file(candidate / MANIFEST_NAME):
                project(candidate, reason='Checkpoint manifest is absent.')
                continue
            manifest, digest = load_manifest(candidate)
            if can_authenticate:
                authenticate_manifest(manifest, master_key)
            managed = (manifest['trigger'] != CheckpointTrigger.EXPLICIT.value
                       and candidate.name == manifest['checkpoint_id'])
            project(candidate, manifest=manifest, digest=digest, managed=managed)
            if not managed:
                outcomes.append(WorkResult(candidate, 'retained', 'checkpoint does not belong to the managed ring'))
                continue
            if not can_authenticate:
                continue  # Unauthenticated observations never enter an authoritative selection.
            entries.append(CheckpointInventoryEntry(
                checkpoint_id=str(manifest['checkpoint_id']), path=candidate,
                created_at=parse_timestamp(manifest['created_at'], field='created_at'),
                manifest_digest=digest, source_digest=str(manifest['source_digest']),
                expires_at=None if manifest['expires_at'] is None else
                parse_timestamp(manifest['expires_at'], field='expires_at'),
                declared_compatible=not schema_mismatches(manifest),
                pre_import=manifest['trigger'] == CheckpointTrigger.PRE_IMPORT.value,
            ))
        except UnsupportedCheckpointFormat as exc:
            outcomes.append(WorkResult(candidate, 'retained', str(exc)))
            project(candidate, reason=str(exc), unsupported=True)
        except FileNotFoundError:
            outcomes.append(WorkResult(candidate, 'absent', 'checkpoint was already removed'))
        except (OSError, CheckpointError, ValueError) as exc:
            outcomes.append(WorkResult(candidate, 'failed', str(exc)))
            project(candidate, reason=str(exc))
    ordered = tuple(sorted(entries, key=lambda item: (item.created_at, item.checkpoint_id), reverse=True))
    order = {str(item.path.absolute()): i for i, item in enumerate(ordered)}
    artifacts.sort(key=lambda item: (order.get(item.path, len(order)), item.path))
    return CheckpointCensus(ordered, tuple(outcomes), tuple(artifacts), tuple(issues),
                            scope_error=scope_error, truncated=truncated)


def observe_managed(home: Path, budget: ObservationBudget):
    """Observe declarations without key resolution, canonical reads or leases."""
    root = home / 'recovery' / 'checkpoints'
    try:
        budget.require_directory(root)
    except FileNotFoundError:
        return
    census = read_managed(
        root, None, home=home, authenticate=False,
        seconds=max(0.0, budget.deadline - time.monotonic()),
        max_entries=min(budget.remaining, MAX_ARTIFACT_OBSERVATIONS),
    )
    budget.remaining -= len(census.artifacts)
    for outcome in census.outcomes:
        if outcome.status in {'failed', 'deferred'}:
            budget.note(f'{outcome.path}: {outcome.reason}')
    for issue in census.issues:
        budget.note(issue)
    yield from census.artifacts
