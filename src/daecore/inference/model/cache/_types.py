"""Shared model ownership records and collection results."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

MODEL_CACHE_GRACE_SECONDS = 7 * 86400.0


# Runtime custody supplies selected and rollback paths. An exception from
# that reader blocks deletion rather than guessing which runtimes are live.
RuntimeTargets = Callable[[], Iterable[Path]]


RemovalRecorder = Callable[[str, Path, int, str], None]


class ModelCacheScanError(RuntimeError):
    """A cache directory could not be enumerated safely."""


@dataclass(frozen=True, slots=True)
class BundleArtifact:
    path: str
    sha256: str
    bytes: int


@dataclass(frozen=True, slots=True)
class BundleRecord:
    path: Path
    bundle: str
    revision: str
    manifest_sha256: str
    artifacts: tuple[BundleArtifact, ...]
    source: str | None


@dataclass(frozen=True, slots=True)
class CacheInventory:
    managed_bundles: int
    protected_bundles: int
    partial_bundles: int
    logical_bundle_bytes: int
    unique_bundle_bytes: int
    hardlink_savings_bytes: int
    blob_bytes: int
    staging_bytes: int
    eligible_bundle_bytes: int
    blockers: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "managed_bundles": self.managed_bundles,
            "protected_bundles": self.protected_bundles,
            "partial_bundles": self.partial_bundles,
            "logical_bundle_bytes": self.logical_bundle_bytes,
            "unique_bundle_bytes": self.unique_bundle_bytes,
            "hardlink_savings_bytes": self.hardlink_savings_bytes,
            "blob_bytes": self.blob_bytes,
            "staging_bytes": self.staging_bytes,
            "eligible_bundle_bytes": self.eligible_bundle_bytes,
            "collection_blockers": list(self.blockers),
        }


@dataclass(frozen=True, slots=True)
class CacheCollectionReport:
    """Removed names and addressed logical bytes, not reclaimed allocation."""
    deleted_bundles: int = 0
    deleted_staging: int = 0
    deleted_blobs: int = 0
    deleted_leases: int = 0
    skipped: int = 0
    bundle_bytes_removed: int = 0
    staging_bytes_removed: int = 0
    blob_bytes_removed: int = 0
    lease_bytes_removed: int = 0
    blockers: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def deleted(self) -> int:
        return (
            self.deleted_bundles
            + self.deleted_staging
            + self.deleted_blobs
            + self.deleted_leases
        )

    @property
    def bytes_removed(self) -> int:
        return (
            self.bundle_bytes_removed
            + self.staging_bytes_removed
            + self.blob_bytes_removed
            + self.lease_bytes_removed
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "deleted": self.deleted,
            "deleted_bundles": self.deleted_bundles,
            "deleted_staging": self.deleted_staging,
            "deleted_blobs": self.deleted_blobs,
            "deleted_leases": self.deleted_leases,
            "skipped": self.skipped,
            "bundle_bytes_removed": self.bundle_bytes_removed,
            "staging_bytes_removed": self.staging_bytes_removed,
            "blob_bytes_removed": self.blob_bytes_removed,
            "lease_bytes_removed": self.lease_bytes_removed,
            "bytes_removed": self.bytes_removed,
            "blockers": list(self.blockers),
            "errors": list(self.errors),
        }
