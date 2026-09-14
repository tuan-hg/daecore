"""Fresh-from-disk source inventory capture and diffing.

A *complete normalized source inventory* -- every eligible source file with its
current content hash -- is the authority for publication correctness. File-system
events are only replay hints and liveness evidence; this module produces the
authoritative picture by re-walking and re-hashing the CURRENT on-disk state.

The capture is byte-for-byte comparable to the ``build_sources`` rows sealed at
build start (see ``retrieval/build/state.py`` and
``retrieval/build/identity.source_revision_from_configs``): it re-derives per-
source membership with the same ``expand_paths`` expansion the build froze,
normalizes paths with the same ``DiscoveryContentSnapshotStore.source_key``
convention, and hashes raw file bytes with the same streaming SHA-256 the
admission snapshot used -- only re-read from disk NOW rather than from the
admission-time snapshot. Diffing a sealed inventory against a fresh capture is
therefore exact.

Failures are fail-closed: a missing or unreadable workspace root or declared
source anchor, an unreadable file, or a file that keeps changing while it is
being hashed, raises a typed error naming the path so a later reconcile loop
can abort rather than silently omit an input. Absence is never authorization:
a root that expands to nothing because it is GONE would otherwise read as an
authorized deletion of everything under it, while a present anchor that
legitimately matches zero files is an ordinary empty capture. Reducing past a
missing root requires the caller's explicit destructive authorization
(``allow_missing_roots``); this module never reads the environment for it.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from daecore.parsers import expand_paths
from daecore.retrieval.build.contract import SourceSnapshotItem

_HASH_BLOCK_BYTES = 1024 * 1024
_STABILITY_RETRIES = 3


class InventoryCaptureError(Exception):
    """Base error for a fail-closed inventory capture."""


class InventoryUnreadableError(InventoryCaptureError):
    """A declared source root or file could not be read."""


class InventoryUnstableError(InventoryCaptureError):
    """A source file kept changing while it was being hashed."""


@dataclass(frozen=True, order=True)
class InventoryItem:
    """Current bytes for one stable source identity, captured from disk."""

    workspace_id: str
    source_name: str
    normalized_path: str
    content_sha256: str

    @property
    def identity(self) -> tuple[str, str, str]:
        return self.workspace_id, self.source_name, self.normalized_path


@dataclass(frozen=True)
class SourceInventory:
    """The complete captured source membership for one or more workspaces."""

    items: tuple[InventoryItem, ...]

    @classmethod
    def from_items(cls, items: Iterable[InventoryItem]) -> SourceInventory:
        by_identity: dict[tuple[str, str, str], InventoryItem] = {}
        for item in items:
            by_identity[item.identity] = item
        return cls(items=tuple(sorted(by_identity.values())))

    @property
    def sha256(self) -> str:
        payload = json.dumps(
            [asdict(item) for item in self.items],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def is_empty(self) -> bool:
        return not self.items

    def as_source_revision_items(self) -> tuple[SourceSnapshotItem, ...]:
        """Project into ``SourceSnapshotItem`` for building a ``SourceRevision``."""
        return tuple(
            SourceSnapshotItem(
                workspace_id=item.workspace_id,
                source_name=item.source_name,
                normalized_path=item.normalized_path,
                content_sha256=item.content_sha256,
            )
            for item in self.items
        )


@dataclass(frozen=True)
class InventoryDiff:
    """Item-level delta between two captured inventories."""

    created: tuple[InventoryItem, ...]
    changed: tuple[InventoryItem, ...]
    deleted: tuple[InventoryItem, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.created or self.changed or self.deleted)


def _stable_file_sha256(path: Path) -> str:
    """Stream a raw-bytes SHA-256, re-checking the file did not move mid-hash.

    Mirrors the admission snapshot's stability guard (size + mtime observed on
    the open handle before and after the read) so an unchanged file hashes to
    the exact value ``build_sources`` sealed. A file that keeps changing across
    bounded retries fails closed rather than sealing a torn read.
    """
    for _attempt in range(_STABILITY_RETRIES + 1):
        digest = hashlib.sha256()
        try:
            with open(path, "rb") as handle:
                before = os.fstat(handle.fileno())
                position = 0
                while block := handle.read(_HASH_BLOCK_BYTES):
                    digest.update(block)
                    position += len(block)
                after = os.fstat(handle.fileno())
        except OSError as exc:
            raise InventoryUnreadableError(
                f"source file is not readable: {path}: {exc}"
            ) from exc
        if (
            position == before.st_size
            and after.st_size == before.st_size
            and after.st_mtime_ns == before.st_mtime_ns
        ):
            return digest.hexdigest()
    raise InventoryUnstableError(
        f"source file kept changing while being hashed: {path}"
    )


def capture_current_inventory(
    configs: Iterable[object],
    *,
    allow_missing_roots: bool = False,
) -> SourceInventory:
    """Re-walk and re-hash the CURRENT on-disk inventory for each config.

    ``configs`` mirrors ``source_revision_from_configs``: an iterable of resolved
    workspace configs, each exposing ``workspace_id``, ``repo_root``, and
    ``sources`` (each source exposing ``name``, ``path``, ``path_glob``,
    ``glob``, ``recursive``, ``exclude_globs``). Membership is re-derived with
    the same ``expand_paths`` expansion the build froze, so the capture is
    byte-for-byte comparable to the sealed ``build_sources`` rows.

    Fail-closed: an unreadable source root/file or a file that will not settle
    while hashing raises a typed error naming the path. Every declared
    workspace root, and every concrete ``path`` anchor a source declares, must
    exist: ``expand_paths`` expands an absent one to NOTHING, and an empty
    expansion for a tree that is merely unavailable would read downstream as
    an authorized deletion of all of it. A present root or anchor that
    matches zero files is a legitimate empty capture. ``allow_missing_roots``
    is the caller-supplied destructive authorization: with it, a missing root
    or anchor contributes nothing instead of raising.
    """
    # Lazy import: keep the module-level package-layering graph free of a
    # retrieval -> admission discovery edge (matching how the indexer reaches the walker).
    from daecore.admission.discovery import DiscoveryContentSnapshotStore

    source_key = DiscoveryContentSnapshotStore.source_key
    items: list[InventoryItem] = []
    for config in configs:
        workspace_id = str(getattr(config, "workspace_id", "") or "")
        if not workspace_id:
            raise ValueError("resolved build config has no workspace id")
        repo_root = Path(config.repo_root)
        # Path.is_dir swallows OSError, so a permission-broken root reads the
        # same as a missing one: both fail closed here.
        if not repo_root.is_dir():
            if allow_missing_roots:
                continue
            raise InventoryUnreadableError(
                f"workspace root is missing or unreadable: {repo_root} "
                f"(workspace {workspace_id!r})"
            )
        for source in config.sources:
            source_name = str(getattr(source, "name", "") or "")
            if not source_name:
                raise ValueError(
                    f"workspace {workspace_id!r} has a source without a name"
                )
            anchor_value = getattr(source, "path", None)
            if anchor_value:
                # The same resolution expand_paths applies to `path`, minus
                # the walk: an anchor that resolves to nothing on disk is a
                # declared input that cannot be seen, not an empty match.
                anchor = Path(anchor_value).expanduser()
                if not anchor.is_absolute():
                    anchor = repo_root / anchor
                if not anchor.exists():
                    if allow_missing_roots:
                        continue
                    raise InventoryUnreadableError(
                        f"declared source anchor is missing or unreadable: "
                        f"{anchor} (source {source_name!r} in workspace "
                        f"{workspace_id!r})"
                    )
            try:
                paths = expand_paths(
                    getattr(source, "path", None),
                    getattr(source, "path_glob", None),
                    getattr(source, "glob", None),
                    bool(getattr(source, "recursive", False)),
                    repo_root,
                    exclude_globs=getattr(source, "exclude_globs", ()),
                )
            except OSError as exc:
                raise InventoryUnreadableError(
                    f"source {source_name!r} in workspace {workspace_id!r} could not "
                    f"be walked from {repo_root}: {exc}"
                ) from exc
            for path in paths:
                normalized_path = source_key(repo_root, Path(path)).replace("\\", "/")
                items.append(
                    InventoryItem(
                        workspace_id=workspace_id,
                        source_name=source_name,
                        normalized_path=normalized_path,
                        content_sha256=_stable_file_sha256(Path(path)),
                    )
                )
    return SourceInventory.from_items(items)


def diff_inventories(
    before: SourceInventory,
    after: SourceInventory,
) -> InventoryDiff:
    """Compute the created / changed / deleted delta between two captures.

    Identity is ``(workspace_id, source_name, normalized_path)``; a matched
    identity whose content hash differs is *changed* (carrying the AFTER bytes).
    """
    before_by_id = {item.identity: item for item in before.items}
    after_by_id = {item.identity: item for item in after.items}
    created = tuple(
        sorted(item for key, item in after_by_id.items() if key not in before_by_id)
    )
    deleted = tuple(
        sorted(item for key, item in before_by_id.items() if key not in after_by_id)
    )
    changed = tuple(
        sorted(
            after_item
            for key, after_item in after_by_id.items()
            if key in before_by_id
            and before_by_id[key].content_sha256 != after_item.content_sha256
        )
    )
    return InventoryDiff(created=created, changed=changed, deleted=deleted)


__all__ = [
    "InventoryCaptureError",
    "InventoryDiff",
    "InventoryItem",
    "InventoryUnreadableError",
    "InventoryUnstableError",
    "SourceInventory",
    "capture_current_inventory",
    "diff_inventories",
]
