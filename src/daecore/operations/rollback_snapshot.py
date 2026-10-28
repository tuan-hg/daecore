"""Journal-bound rollback snapshot artifacts shared by offline recovery owners.

A rollback snapshot is the durable pre-mutation copy an offline operation
publishes before touching its targets, bound to exactly one journal id.
Every family (import, restore, ...) shares the same integrity surface: a
hex-validated journal id in the directory name, a manifest whose
``journal_hash`` seals its own fields, and a full-content digest that never
trusts the manifest. Keeping that surface in one place keeps every family's
guarantee identical — a hardening fix lands for all owners at once.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from daecore import file_probe
from daecore.file_hash import sha256_file


@dataclass(frozen=True)
class TreeSnapshotEntry:
    relative_path: str
    kind: str
    size: int | None = None
    content_sha256: str | None = None
    symlink_target: str | None = None


@dataclass(frozen=True)
class VerifiedTreeCopy:
    """Equal tree contents plus the physical files observed during verification."""

    source: Path
    destination: Path
    source_stamps: MappingProxyType
    destination_stamps: MappingProxyType

    def copied_identity(self, relative_path: str, expected: tuple[int, ...] | None = None) -> tuple[int, int, int, int]:
        before = self.source_stamps.get(relative_path)
        after = self.destination_stamps.get(relative_path)
        if before is None or after is None or (expected is not None and before != expected):
            raise RuntimeError(f'copied ownership does not match the verified source: {relative_path}')
        for root, observed in ((self.source, before), (self.destination, after)):
            info = (root / relative_path).lstat()
            current = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            if current != observed or not stat.S_ISREG(info.st_mode):
                raise RuntimeError(f'copied file changed after verification: {relative_path}')
        return after


def _copy_stamps(root: Path, excluded: frozenset[str]) -> dict[str, tuple[int, int, int, int]]:
    if file_probe.path_is_symlink(root) or file_probe.path_is_junction(root) or not file_probe.path_is_dir(root):
        raise RuntimeError('copied tree root is not a physical directory')
    result = {}

    def walk(directory: Path) -> None:
        with os.scandir(directory) as children:
            for child in children:
                path = Path(child.path)
                relative = path.relative_to(root).as_posix()
                if relative in excluded:
                    continue
                info = path.lstat()
                if stat.S_ISDIR(info.st_mode):
                    if getattr(info, 'st_file_attributes', 0) & 0x400:
                        raise RuntimeError(f'copied tree contains a directory junction: {relative}')
                    walk(path)
                elif stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
                    result[relative] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
                else:
                    raise RuntimeError(f'copied tree contains an unsupported path: {relative}')

    walk(root)
    return result


def verify_tree_copy(source: Path, destination: Path, *, excluded: frozenset[str] = frozenset()) -> VerifiedTreeCopy:
    """Verify independent copy contents before any owner rebinds file identity."""
    source, destination = Path(source), Path(destination)
    before = _copy_stamps(source, excluded)
    copied = _copy_stamps(destination, excluded)
    original_entries = tree_snapshot_entries(source, label='copy source', excluded_relative_paths=excluded, allow_empty=True)
    copied_entries = tree_snapshot_entries(destination, label='copied payload', excluded_relative_paths=excluded, allow_empty=True)
    if original_entries != copied_entries:
        raise RuntimeError('copied payload does not match its source')
    if before != _copy_stamps(source, excluded) or copied != _copy_stamps(destination, excluded):
        raise RuntimeError('copied payload changed during verification')
    return VerifiedTreeCopy(source, destination, MappingProxyType(before), MappingProxyType(copied))


def tree_snapshot_entries(
    snapshot_root: Path,
    *,
    label: str,
    error: type[Exception] = RuntimeError,
    excluded_relative_paths: set[str] | frozenset[str] = frozenset(),
    allow_empty: bool = False,
) -> tuple[TreeSnapshotEntry, ...]:
    """Describe a complete tree without following symlinks."""
    root = Path(snapshot_root)
    if file_probe.path_is_symlink(root) or file_probe.path_is_junction(root) or not file_probe.path_is_dir(root):
        raise error(f"{label} root is not a real directory")

    excluded: set[str] = set()
    for value in excluded_relative_paths:
        normalized = Path(value).as_posix()
        if (
            not normalized
            or normalized.startswith("/")
            or normalized in {".", ".."}
            or any(part in {"", ".", ".."} for part in normalized.split("/"))
        ):
            raise error(f"{label} exclusion is invalid")
        excluded.add(normalized)

    entries: list[TreeSnapshotEntry] = []

    def walk(directory: Path, relative_parent: Path) -> None:
        try:
            children = sorted(os.scandir(directory), key=lambda item: item.name)
        except OSError as exc:
            raise error(f"{label} could not be read: {exc}") from exc
        for child in children:
            relative_path = relative_parent / child.name
            relative = relative_path.as_posix()
            if relative in excluded:
                continue
            path = Path(child.path)
            try:
                is_link = child.is_symlink()
                is_directory = child.is_dir(follow_symlinks=False)
                is_file = child.is_file(follow_symlinks=False)
            except OSError as exc:
                raise error(f"{label} contains an unreadable path") from exc
            if is_link:
                try:
                    target = os.readlink(path)
                except OSError as exc:
                    raise error(f"{label} contains an unreadable symlink") from exc
                entries.append(TreeSnapshotEntry(relative, "symlink", symlink_target=target))
            elif is_directory:
                if getattr(child.stat(follow_symlinks=False), 'st_file_attributes', 0) & 0x400:
                    raise error(f'{label} contains a directory junction: {relative}')
                entries.append(TreeSnapshotEntry(relative, "directory"))
                walk(path, relative_path)
            elif is_file:
                try:
                    size = child.stat(follow_symlinks=False).st_size
                    content_sha256 = sha256_file(path)
                except OSError as exc:
                    raise error(f"{label} contains an unreadable file") from exc
                entries.append(
                    TreeSnapshotEntry(
                        relative,
                        "file",
                        size=size,
                        content_sha256=content_sha256,
                    )
                )
            else:
                raise error(f"{label} contains an unsupported path")

    walk(root, Path())
    if not entries and not allow_empty:
        raise error(f"{label} is empty")
    return tuple(entries)


def tree_snapshot_sha256(
    snapshot_root: Path,
    *,
    label: str,
    error: type[Exception] = RuntimeError,
    excluded_relative_paths: set[str] | frozenset[str] = frozenset(),
    allow_empty: bool = False,
) -> str:
    """Digest a complete directory tree without following symlinks.

    Relative path, entry kind, empty directories, symlink targets, file size,
    and file content are bound. Timestamps and other host-specific metadata are
    deliberately excluded. Exclusions are exact POSIX-style relative paths;
    excluding a directory excludes its complete subtree.
    """
    entries = tree_snapshot_entries(
        snapshot_root,
        label=label,
        error=error,
        excluded_relative_paths=excluded_relative_paths,
        allow_empty=allow_empty,
    )

    digest = hashlib.sha256()
    for entry in entries:
        relative = entry.relative_path.encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        if entry.kind == "symlink":
            digest.update(b"L")
            target = os.fsencode(entry.symlink_target or "")
            digest.update(len(target).to_bytes(8, "big"))
            digest.update(target)
        elif entry.kind == "directory":
            digest.update(b"D")
        elif entry.kind == "file":
            digest.update(b"F")
            size = entry.size
            if size is None or entry.content_sha256 is None:
                raise error(f"{label} contains an invalid file record")
            digest.update(size.to_bytes(8, "big"))
            digest.update(bytes.fromhex(entry.content_sha256))
        else:
            raise error(f"{label} contains an unsupported path")
    return digest.hexdigest()


def rollback_journal_hash(manifest: dict[str, Any]) -> str:
    """Seal every manifest field except the hash slot itself."""
    fields = dict(manifest)
    fields.pop("journal_hash", None)
    payload = json.dumps(
        fields,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class RollbackSnapshotFamily:
    """One operation's rollback-snapshot naming, binding, and error surface."""

    label: str
    operation_type: str
    error: type[Exception]

    def rollback_dir_path(self, root: Path, journal_id: str) -> Path:
        normalized = str(journal_id).strip()
        if not normalized or any(ch not in "0123456789abcdef" for ch in normalized):
            raise self.error(f"{self.label} journal id is invalid")
        return Path(root).resolve() / 'work' / f'{self.label}-rollback-{normalized}' / 'payload'

    def allocate(self, root: Path, journal_id: str):
        """Create work before snapshot bytes; retain before the first mutation."""
        from daecore.operation_files import WorkArea

        path = self.rollback_dir_path(root, journal_id)
        if file_probe.path_exists(path):
            raise self.error(f'{self.label} recovery snapshot already exists')
        return WorkArea(root).allocate(
            f'{self.label}-rollback', work_id=journal_id,
            reason='rollback snapshot creation has not reached mutation', reference=journal_id,
        )

    @contextlib.contextmanager
    def read(self, root: Path, journal_id: str):
        """Join the snapshot lifetime before reading its immutable payload."""
        from daecore._exclusive_lock import LockHeldError
        from daecore.operation_files import WorkArea, WorkError

        path = self.rollback_dir_path(root, journal_id)
        context = WorkArea(root).read_payload(path.parent)
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(context)
            except (OSError, WorkError, LockHeldError) as exc:
                raise self.error(f'{self.label} recovery snapshot is unavailable: {exc}') from exc
            yield path

    def release(self, root: Path, journal_id: str):
        """Release a proved completion; busy readers leave a retryable result."""
        from daecore._exclusive_lock import LockHeldError
        from daecore.operation_files import WorkArea, WorkError, WorkResult

        area = WorkArea(root)
        path = self.rollback_dir_path(root, journal_id)
        try:
            group_path = path.parent
            if not file_probe.path_exists(group_path):
                return WorkResult(group_path, 'absent', 'rollback copy is already removed')
            if area.retention(group_path) == 'ready':
                return area.collect_released(group_path)
            with area.open(group_path, timeout=0) as group:
                group.release(reason='verified maintenance released its rollback dependency')
            if group.cleanup is None:
                raise WorkError('rollback cleanup returned no result')
            return group.cleanup
        except FileNotFoundError:
            return WorkResult(path, 'absent', 'rollback copy is already removed')
        except LockHeldError:
            return WorkResult(path, 'deferred', 'rollback copy still has an active owner or reader')
        except (OSError, WorkError) as exc:
            return WorkResult(path, 'failed', str(exc))

    def snapshot_sha256(self, snapshot_root: Path) -> str:
        """Digest the complete snapshot tree without following symlinks."""
        return tree_snapshot_sha256(
            snapshot_root,
            label=f"{self.label} recovery snapshot",
            error=self.error,
        )

    def load_manifest_header(
        self,
        snapshot_root: Path,
        *,
        journal_id: str,
    ) -> dict[str, Any]:
        """Read one manifest and validate the shared journal binding.

        Family-specific sections stay with the caller; this validates only
        the shell every family shares: parseable JSON object, schema
        version, operation binding, journal id, and the sealed hash.
        """
        manifest_path = snapshot_root / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise self.error(f"{self.label} recovery journal is unreadable") from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != 1
            or manifest.get("operation_type") != self.operation_type
            or manifest.get("journal_id") != journal_id
            or manifest.get("journal_hash") != rollback_journal_hash(manifest)
        ):
            raise self.error(f"{self.label} recovery journal is invalid")
        return manifest


def rollback_preserved_message(
    action: str,
    failure: BaseException,
    rollback_exc: BaseException,
    snapshot_path,
) -> str:
    """One message shape for 'rollback failed; snapshot preserved' faults.

    Every destructive replacement path (checkpoint restore, continuity-transfer
    publication) reports the preserved recovery-snapshot path through this formatter so
    operators and runbooks can rely on a single wording, and a fix to the
    preserve-on-double-failure behavior lands everywhere at once.
    """
    return (
        f'{action} failed ({failure}); rollback also failed ({rollback_exc}); '
        f'recovery snapshot preserved at {snapshot_path}'
    )


__all__ = [
    "RollbackSnapshotFamily",
    "TreeSnapshotEntry",
    "rollback_journal_hash",
    "rollback_preserved_message",
    "tree_snapshot_entries",
    "tree_snapshot_sha256",
]
