"""Deliver a managed bundle: fetch what is missing, prove its bytes, publish them, then say it is ready.

Downloads go through a stable folder beside the bundle, so an interrupted one continues. Each file is published
atomically, and the sentinel is written only after the whole manifest verifies. Nothing here prunes another bundle.
"""
from __future__ import annotations

import contextlib
import importlib
import logging
import os
import shutil
import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path

from daecore.filesystem_walk import physical_path
from daecore.inference.model._file_identity import FileStamp, file_stamp
from daecore.inference.model.assets import (
    ArtifactFile,
    ManagedBundle,
    ModelAssetsReadOnly,
    artifact_path,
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
from daecore.inference.model.stage_lock import bundle_staging_dir, model_stage_lock
from daecore.operation_files import replace_file


def cleanup_bundle_staging(dest: Path) -> None:
    """Drop transfer scratch after the verified bundle is durable."""

    staging = physical_path(bundle_staging_dir(dest))
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)


def bundle_staging_bytes(dest: Path) -> int:
    """Bytes currently sitting in the bundle's staging directory."""

    total = 0
    try:
        for root, _dirs, files in os.walk(physical_path(bundle_staging_dir(dest))):
            for name in files:
                with contextlib.suppress(OSError):
                    total += (Path(root) / name).stat().st_size
    except OSError:
        return total
    return total


#
# True once a server boot path arms `suppress_staging_progress`. Module-level
# rather than an env probe so an in-process server and a CLI run in the same
# interpreter cannot be confused for one another.
_SERVER_CONTEXT = False


def suppress_staging_progress() -> None:
    """Mark this process as a server, so staging never draws progress.

    A server's stderr is an undrained pipe: a progress bar written to it fills
    the OS buffer and blocks the daemon's bind path, so a download there must
    stay silent no matter what the stream claims about itself."""
    global _SERVER_CONTEXT
    _SERVER_CONTEXT = True


def staging_progress_allowed() -> bool:
    """True when a staging download may draw hub progress on stderr."""
    if _SERVER_CONTEXT:
        return False
    try:
        return bool(sys.stderr.isatty())
    except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
        return False


def _quiet_hub_noise() -> None:
    """Silence hub telemetry + symlink chatter. ``setdefault`` keeps any
    explicit operator override; nothing reads either variable as intent, so
    both are safe to leave set for the process."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


def _hub_switch(name: str):
    """The hub's progress switch ``name``, or None for a hub version without it:
    the one absence quieting steps around. A hub that cannot be imported fails
    here with its own error. Swallowing it only postpones the failure to the
    download, where a half-imported module can raise something unrelated, such
    as a missing name inside asyncio, instead of the cause."""
    return getattr(importlib.import_module("huggingface_hub.utils"), name, None)


def quiet_hub_download() -> None:
    """Suppress huggingface_hub's stderr chatter (telemetry, symlink and
    unauthenticated-request warnings, and — outside an attached terminal —
    progress bars). Staging can run on a daemon thread whose stderr is an
    undrained pipe; unbounded chatter fills the OS buffer and blocks the bind
    path. setdefault preserves any explicit operator override.

    The progress branch is STICKY by design for interactive-policy stages
    (the embedder path): a present ``HF_HUB_DISABLE_PROGRESS_BARS`` reads as
    operator intent later. Quiet stages must not call this — they scope their
    silence through :func:`quiet_hub_progress` so nothing outlives them."""
    _quiet_hub_noise()
    if not staging_progress_allowed():
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        disable = _hub_switch("disable_progress_bars")
        if disable is not None:
            disable()
        return
    if "HF_HUB_DISABLE_PROGRESS_BARS" in os.environ:
        return  # explicit operator opt-out outranks the terminal
    # The hub's progress switch is process-global and sticky: an earlier
    # non-interactive stage in this process would otherwise keep bars off
    # for the terminal-attached one that follows.
    enable = _hub_switch("enable_progress_bars")
    if enable is not None:
        enable()


@contextlib.contextmanager
def quiet_hub_progress():
    """Keep ONE staging download's hub progress quiet, and only that one.

    For stages that render their own progress (or none). Two properties matter
    more than the silence:

    - It leaves no ``HF_HUB_DISABLE_PROGRESS_BARS`` behind. That variable is
      read as *operator intent* — `quiet_hub_download` lets a present value
      outrank an attached terminal — so a stage that plants it permanently
      makes every later stage in the process look opted out.
    - It drives the hub's programmatic switch, not the environment. The hub
      binds ``HF_HUB_DISABLE_PROGRESS_BARS`` into a module constant at import,
      so writing it after import quiets nothing in this process.

    An explicitly set variable is honoured either way (``1`` already disables
    bars hub-side; ``0`` is an operator asking to see them) and so is a
    suppression already in force, which is left exactly as found."""
    revert = None
    if "HF_HUB_DISABLE_PROGRESS_BARS" not in os.environ:
        disabled, disable, enable = (_hub_switch(name) for name in (
            "are_progress_bars_disabled", "disable_progress_bars", "enable_progress_bars"))
        if None not in (disabled, disable, enable) and not disabled():
            disable()
            revert = enable
    try:
        yield
    finally:
        # Restored in `finally`: the checksum/completeness refusals raise out
        # of the download, and a suppression left behind there silences the
        # next stage exactly as a process-wide one would.
        if revert is not None:
            revert()


def _staging_output_guard():
    """Step an active CLI flow aside while the hub draws its progress bar.

    The bar is a third-party direct write to the same terminal: without this
    the flow repaints over it and leaves stale rows behind. Inert when
    progress is suppressed, and never a hard dependency — if the renderer
    cannot be reached there is no flow to suspend."""
    if not staging_progress_allowed():
        return contextlib.nullcontext()
    try:
        from daecore import live_output
        return live_output.suspended()
    except Exception:  # noqa: BLE001 — cosmetic guard, never fail staging
        return contextlib.nullcontext()


# A connection that cannot be opened is tried again this many times, this
# far apart, before the download counts as failed.
_FETCH_ATTEMPTS = 3
_FETCH_RETRY_SECONDS = 5.0


def _fetch_artifact(download, repo: str, source_path: str, **options) -> Path:
    """Download one file, trying again when the network drops for a moment.

    The hub library resumes a transfer that breaks part-way by itself. What
    it does not cover is a connection that cannot be opened at all, which it
    reports as a file it could find neither online nor on disk; that report
    is the only fault tried again here. Files already downloaded are kept, so
    each try continues from them.
    """
    from huggingface_hub.errors import LocalEntryNotFoundError

    for attempt in range(1, _FETCH_ATTEMPTS + 1):
        try:
            return Path(download(repo, source_path, **options))
        except LocalEntryNotFoundError:
            if attempt == _FETCH_ATTEMPTS:
                raise
            time.sleep(_FETCH_RETRY_SECONDS)
    raise AssertionError('unreachable')


class _Stage:
    """One bundle's delivery, while its stage lock is held."""

    def __init__(self, bundle: ManagedBundle, name: str) -> None:
        self.bundle, self.name = bundle, name
        self.dest = bundle.dir()
        self.staging = bundle_staging_dir(self.dest)
        # Every entry binds verified bytes to their identity after publication. The final checks compare these
        # identities, which avoids another read of the whole bundle.
        self.proofs: dict[str, FileStamp] = {}

    def deliver(self, verify_extra: Callable[[Path], None] | None) -> None:
        self.dest.mkdir(parents=True, exist_ok=True)
        self.staging.mkdir(parents=True, exist_ok=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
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
            return stamp
        if not materialize_verified_blob(item.local_sha256, item.local_bytes, target):
            return None
        stamp = file_stamp(target)
        if stamp is None:
            raise RuntimeError(f"staging {self.name}: shared artifact disappeared: {item.local_path}")
        return stamp

    def _fetch(self, item: ArtifactFile) -> FileStamp:
        """Download one file and publish it, or leave nothing a later run could take for it."""
        from daecore.inference.model.blob_store import remember_verified_artifact

        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:  # pragma: no cover - base dependency
            raise RuntimeError("huggingface_hub is required to stage managed model bundles") from exc
        # The hub adds names after its own length checks. Pass a Windows-safe root before any temporary child
        # is derived.
        fetched = _fetch_artifact(hf_hub_download, self.bundle.hf_repo, item.source_path, revision=self.bundle.revision,
                                  local_dir=str(physical_path(self.staging)))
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
    quiet: bool = False,
    label: str | None = None,
) -> Path:
    """Deliver, verify and publish one managed bundle, and return its folder.

    A file that already verifies is never fetched again. After a failure the staging folder stays, so a retry from
    any process continues. ``verify_extra`` checks the registration against the delivered files before the bundle
    counts as ready. ``quiet`` suppresses hub progress even on an attached terminal, for callers that render their
    own. ``wait=False`` raises :class:`ModelStageBusy` instead of queueing behind another stager.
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
        with _hub_output(quiet):
            _Stage(bundle, name).deliver(verify_extra)
    return dest


def _hub_output(quiet: bool):
    if quiet:
        # Scoped silence: a quiet stage must not plant the sticky progress opt-out that the interactive policy
        # reads as operator intent, which would mute a later watched stage.
        _quiet_hub_noise()
        return quiet_hub_progress()
    quiet_hub_download()
    return _staging_output_guard()


__all__ = [
    "bundle_staging_bytes",
    "cleanup_bundle_staging",
    "quiet_hub_download",
    "quiet_hub_progress",
    "stage_managed_bundle",
    "suppress_staging_progress",
]
