"""Deliver a managed bundle: fetch what is missing, prove its bytes, publish them, then say it is ready.

Downloads go through a stable folder beside the bundle, so an interrupted one continues. Each file is published
atomically, and the sentinel is written only after the whole manifest verifies. Nothing here prunes another bundle.
"""
from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

from daecore.filesystem_walk import physical_path
from daecore.inference.model._file_identity import FileStamp, file_stamp
from daecore.inference.model.assets import (
    ArtifactFile,
    ManagedBundle,
    ModelAssetsReadOnly,
    artifact_path,
    expected_download_bytes,
    proofs_unchanged,
    read_only_model_opens,
    verified_artifact_stamp,
)
from daecore.inference.model.bundle_state import (
    bundle_ready,
    bundle_stamp,
    hash_verified,
    record_verified,
    sentinel_is_current,
    write_bundle_sentinel,
)
from daecore.inference.model.hub_transfer import Transfer
from daecore.inference.model.stage_lock import bundle_staging_dir, model_stage_lock
from daecore.operation_files import replace_file


def cleanup_bundle_staging(dest: Path) -> None:
    """Drop transfer scratch after the verified bundle is durable."""

    staging = physical_path(bundle_staging_dir(dest))
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)


class _Stage:
    """One bundle's delivery, while its stage lock is held."""

    def __init__(self, bundle: ManagedBundle, name: str) -> None:
        self.bundle, self.name = bundle, name
        self.dest = bundle.dir()
        self.staging = bundle_staging_dir(self.dest)
        self.transfer = Transfer(expected_download_bytes(bundle.artifacts))
        # Every entry binds verified bytes to their identity after publication. The final checks compare these
        # identities, which avoids another read of the whole bundle.
        self.proofs: dict[str, FileStamp] = {}

    def deliver(self, verify_extra: Callable[[Path], None] | None) -> None:
        self.dest.mkdir(parents=True, exist_ok=True)
        self.staging.mkdir(parents=True, exist_ok=True)
        for item in self.bundle.artifacts:
            self.proofs[item.local_path] = self._present(item) or self._fetch(item)
        self._require_unchanged("publication")
        if verify_extra is not None:
            self._check_registration(verify_extra)
        self._require_unchanged("final verification")
        self._publish_readiness()
        cleanup_bundle_staging(self.dest)

    def _present(self, item: ArtifactFile) -> FileStamp | None:
        """The proof of a file already here, or copied from the verified files another bundle left."""
        from daecore.inference.model.blob_store import (
            materialize_verified_blob,
            remember_verified_artifact,
        )

        target = artifact_path(self.dest, item.local_path)
        stamp = verified_artifact_stamp(target, item)
        if stamp is not None:
            # Completed files stay independent retry input until the whole preparation has published.
            remember_verified_artifact(target, item.local_sha256, item.local_bytes, stamp)
        elif not materialize_verified_blob(item.local_sha256, item.local_bytes, target):
            return None
        elif (stamp := file_stamp(target)) is None:
            raise RuntimeError(f"staging {self.name}: shared artifact disappeared: {item.local_path}")
        self.transfer.have(item.download_bytes)
        return stamp

    def _fetch(self, item: ArtifactFile) -> FileStamp:
        """Download one file and publish it, or leave nothing a later run could take for it."""
        from daecore.inference.model.blob_store import remember_verified_artifact

        fetched = self.transfer.fetch(self.bundle.hf_repo, item, revision=self.bundle.revision, folder=self.staging)
        target = artifact_path(self.dest, item.local_path)
        published = False
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Publish first, then hash the file in its serving place: one read, and the proof belongs to the exact
            # file the bundle exposes.
            replace_file(fetched, target)
            published = True
            stamp = verified_artifact_stamp(target, item)
            if stamp is None:
                raise RuntimeError(f"staging {self.name}: published bytes do not match the "
                                   f"registered identity of {item.local_path}")
            remember_verified_artifact(target, item.local_sha256, item.local_bytes, stamp)
            return stamp
        except Exception:
            # Wrong published bytes cannot remain eligible for a later per-file skip. The hub restores a moved or
            # deleted source on the next attempt.
            if published:
                target.unlink(missing_ok=True)
            fetched.unlink(missing_ok=True)
            raise

    def _check_registration(self, verify_extra: Callable[[Path], None]) -> None:
        try:
            verify_extra(self.dest)
        except Exception as exc:
            # Every file already matched the registered manifest, so what this check rejects is the registration's
            # own consistency, not a transfer. Downloading the same bytes again cannot fix that: the published
            # files are kept for diagnosis, and without a sentinel the bundle never reads as ready.
            raise RuntimeError(
                f"staging {self.name}: registered artifacts verified but an "
                f"extra registration check failed ({exc}); this is a "
                "model registration inconsistency, not a transfer fault"
            ) from exc

    def _require_unchanged(self, during: str) -> None:
        if not proofs_unchanged(self.dest, self.bundle.artifacts, self.proofs):
            raise RuntimeError(f"staging {self.name}: staged files changed during {during}")

    def _publish_readiness(self) -> None:
        write_bundle_sentinel(self.bundle)
        # The files still have the identities proven above and the sentinel was just written, so this stamp can be
        # remembered without another hash of the payload. Any later change to a file invalidates it as usual.
        stamp = bundle_stamp(self.bundle)
        if (stamp is None or not sentinel_is_current(self.bundle)
                or not proofs_unchanged(self.dest, self.bundle.artifacts, self.proofs)):
            raise RuntimeError(f"staging {self.name}: bundle changed while publishing readiness")
        record_verified(self.bundle, stamp)


def stage_managed_bundle(
    bundle: ManagedBundle,
    *,
    wait: bool = True,
    verify_extra: Callable[[Path], None] | None = None,
    label: str | None = None,
) -> Path:
    """Deliver, verify and publish one managed bundle, and return its folder.

    A file that already verifies is never fetched again. After a failure the staging folder stays, so a retry from
    any process continues. ``verify_extra`` checks the registration against the delivered files before the bundle
    counts as ready. ``wait=False`` raises :class:`ModelStageBusy` instead of queueing behind another stager.
    """
    name = label or bundle.bundle
    dest = bundle.dir()
    # Every model construction passes here, so an unchanged bundle answers from its stamp instead of a full hash.
    # What the stamp cannot vouch for goes to the locked path, which proves the bytes before deciding what to fetch.
    if sentinel_is_current(bundle) and bundle_ready(bundle):
        return dest
    if read_only_model_opens():
        if bundle_ready(bundle):
            return dest
        raise ModelAssetsReadOnly(f"{name} bundle is missing or incomplete in read-only model home: {dest}")
    with model_stage_lock(dest, wait=wait):
        if hash_verified(bundle):  # another stager may have finished while this one waited
            cleanup_bundle_staging(dest)
            return dest
        _Stage(bundle, name).deliver(verify_extra)
    return dest


__all__ = [
    "cleanup_bundle_staging",
    "stage_managed_bundle",
]
