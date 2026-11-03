"""Journal-bound rollback snapshot artifacts shared by offline recovery owners.

A rollback snapshot is the durable pre-mutation copy an offline operation
publishes before touching its targets, bound to exactly one journal id.
Every family (restore, runtime update, transfer) shares the same integrity
surface: a hex-validated journal id in the directory name, a manifest whose
``journal_hash`` seals its own fields, and a full-content digest that never
trusts the manifest. The family also owns how sections are copied in,
checked and copied back, so each operation only names its targets and its
restore order. Keeping that surface in one place keeps every family's
guarantee identical — a hardening fix lands for all owners at once.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.operations.tree_snapshot import tree_snapshot_sha256
from daecore.private_files import control_directory, create_private_directory
from daecore.tree_copy import copy_private_tree, remove_control_file, remove_control_tree

_MANIFEST_SCHEMA_VERSION = 1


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
class SnapshotLayout:
    """The sections one operation's rollback manifest records beside the shared header.

    A ``rows`` section lists copied files as ``{name, target, existed}``; index
    families, which storage copies, add their ``format``. A ``trees`` section
    records one directory as ``{target, existed}``. Each section's copies live in
    a subdirectory named after it, with underscores written as hyphens.
    """

    rows: tuple[str, ...]
    trees: tuple[str, ...] = ()

    def defect(self, root: Path, manifest: Mapping[str, Any]) -> str | None:
        """The first thing wrong with a manifest or its recorded copies, or ``None``."""
        for section in self.rows:
            defect = _rows_defect(root, manifest, section)
            if defect is not None:
                return defect
        for section in self.trees:
            defect = _tree_defect(root, manifest, section)
            if defect is not None:
                return defect
        return None


def _section_directory(root: Path, section: str) -> Path:
    return Path(root) / section.replace('_', '-')


def _section_words(section: str) -> str:
    return section.replace('_', ' ')


def _recorded(entry: object, *names: str) -> bool:
    """Whether a manifest entry records text under ``names`` and whether its target existed."""
    return (
        isinstance(entry, dict)
        and all(isinstance(entry.get(name), str) for name in names)
        and type(entry.get('existed')) is bool
    )


def _rows_defect(root: Path, manifest: Mapping[str, Any], section: str) -> str | None:
    rows = manifest.get(section)
    if not isinstance(rows, list):
        return f'recovery journal section {section} is invalid'
    for row in rows:
        if not _recorded(row, 'name', 'target'):
            return f'recovery journal section {section} is invalid'
        copy = _section_directory(root, section) / row['name']
        if row['existed'] and (not file_probe.path_is_file(copy) or file_probe.path_is_symlink(copy)):
            return f'recovery snapshot is incomplete: {copy}'
    return None


def _tree_defect(root: Path, manifest: Mapping[str, Any], section: str) -> str | None:
    entry = manifest.get(section)
    if not _recorded(entry, 'target'):
        return f'recovery journal {section} metadata is invalid'
    if entry['existed'] and not file_probe.path_is_dir(_section_directory(root, section)):
        return f'recovery {section} snapshot is incomplete'
    return None


@dataclass(frozen=True)
class RollbackSnapshotFamily:
    """One operation's rollback-snapshot naming, binding, copying, and error surface."""

    label: str
    operation_type: str
    error: type[Exception]
    #: Restore and runtime update still copy with plain file operations; transfer
    #: copies privately and checks the custody of every folder it deletes from.
    plain_copies: bool = False

    def capture(
        self,
        root: Path,
        layout: SnapshotLayout,
        *,
        journal_id: str,
        owner_home: Path,
        fields: Mapping[str, Any] | None = None,
    ) -> RollbackCapture:
        """Start a snapshot in a new directory; nothing is a rollback source until it is sealed."""
        return RollbackCapture(
            self, Path(root), layout,
            journal_id=journal_id, owner_home=Path(owner_home), fields=fields or {},
        )

    def load(self, root: Path, layout: SnapshotLayout, *, journal_id: str) -> RollbackSnapshot:
        """Read a sealed snapshot and prove every copy its manifest records is present."""
        root = Path(root)
        manifest = self.load_manifest_header(root, journal_id=journal_id)
        defect = layout.defect(root, manifest)
        if defect is not None:
            raise self.error(f'{self.label} {defect}')
        return RollbackSnapshot(self, root, manifest)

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
            or manifest.get("schema_version") != _MANIFEST_SCHEMA_VERSION
            or manifest.get("operation_type") != self.operation_type
            or manifest.get("journal_id") != journal_id
            or manifest.get("journal_hash") != rollback_journal_hash(manifest)
        ):
            raise self.error(f"{self.label} recovery journal is invalid")
        return manifest


class RollbackCapture:
    """Copy one operation's restore targets into a new snapshot, then seal its manifest.

    Created by :meth:`RollbackSnapshotFamily.capture`. Every row section of the
    layout starts empty; every tree section must be copied before :meth:`seal`.
    """

    def __init__(
        self,
        family: RollbackSnapshotFamily,
        root: Path,
        layout: SnapshotLayout,
        *,
        journal_id: str,
        owner_home: Path,
        fields: Mapping[str, Any],
    ) -> None:
        self.family = family
        self.root = root
        self._layout = layout
        self._owner_home = owner_home
        self._manifest: dict[str, Any] = {
            'schema_version': _MANIFEST_SCHEMA_VERSION,
            'operation_type': family.operation_type,
            'journal_id': journal_id,
            **fields,
            **{section: [] for section in layout.rows},
        }
        self._create_root()

    def section(self, name: str) -> Path:
        """The directory that holds one section's copies."""
        return _section_directory(self.root, name)

    def record(self, section: str, rows: Iterable[Mapping[str, Any]]) -> None:
        """Add rows another owner already copied into :meth:`section`, such as index families."""
        self._rows(section).extend(dict(row) for row in rows)

    def copy_files(self, section: str, sources: Iterable[Path]) -> None:
        """Copy each existing file; a missing one is recorded so restore removes it."""
        rows = self._rows(section)
        directory = self.section(section)
        for source in sources:
            directory.mkdir(parents=True, exist_ok=True)
            existed = file_probe.path_exists(source)
            if existed:
                self._copy_file(source, directory / source.name, section)
            rows.append({'name': source.name, 'target': str(source), 'existed': existed})

    def copy_tree(self, section: str, source: Path) -> None:
        """Copy one directory if it exists; restore then recreates or removes it."""
        if section not in self._layout.trees:
            raise ValueError(f'{section} is not a tree section of this snapshot')
        existed = file_probe.path_exists(source)
        if existed:
            target = self.section(section)
            if self.family.plain_copies:
                shutil.copytree(source, target)
            else:
                create_private_directory(target)
                copy_private_tree(source, target)
        self._manifest[section] = {'target': str(source), 'existed': existed}

    def seal(self) -> Path:
        """Publish the sealed manifest that makes this snapshot a rollback source."""
        from daecore._atomic_file import publish_bytes

        missing = [section for section in self._layout.trees if section not in self._manifest]
        if missing:
            raise ValueError(f'snapshot sections were never copied: {", ".join(missing)}')
        self._manifest['journal_hash'] = rollback_journal_hash(self._manifest)
        payload = (json.dumps(self._manifest, indent=2, sort_keys=True) + '\n').encode('utf-8')
        path = self.root / 'manifest.json'
        try:
            publish_bytes(path, payload, owner_home=self._owner_home)
        except OSError as exc:
            raise self.family.error(f'{self.family.label} recovery journal could not be published') from exc
        return path

    def _create_root(self) -> None:
        if self.family.plain_copies:
            self.root.mkdir(parents=True, exist_ok=True)
            return
        if file_probe.path_exists(self.root):
            raise self.family.error(f'{self.family.label} recovery snapshot already exists')
        with control_directory(self.root.parent, create=True, trusted=True):
            create_private_directory(self.root)

    def _copy_file(self, source: Path, target: Path, section: str) -> None:
        from daecore._atomic_file import atomic_copy_file

        if self.family.plain_copies:
            shutil.copy2(source, target)
        elif not atomic_copy_file(source, target):
            raise self.family.error(f'could not capture {_section_words(section)} for rollback')

    def _rows(self, section: str) -> list[dict[str, Any]]:
        if section not in self._layout.rows:
            raise ValueError(f'{section} is not a row section of this snapshot')
        return self._manifest[section]


@dataclass(frozen=True)
class RollbackSnapshot:
    """A sealed snapshot whose manifest and recorded copies were checked when it was loaded."""

    family: RollbackSnapshotFamily
    root: Path
    manifest: Mapping[str, Any]

    def section(self, name: str) -> Path:
        """The directory that holds one section's copies."""
        return _section_directory(self.root, name)

    def rows(self, section: str) -> list[dict[str, Any]]:
        """One row section's recorded files, as the manifest lists them."""
        return self.manifest[section]

    def restore_files(self, section: str) -> None:
        """Put each recorded file back, and remove each one that did not exist."""
        directory = self.section(section)
        for row in self.rows(section):
            target = Path(row['target'])
            if row['existed']:
                target.parent.mkdir(parents=True, exist_ok=True)
                self._copy_back(directory / row['name'], target, section)
            elif self.family.plain_copies:
                target.unlink(missing_ok=True)
            else:
                remove_control_file(target)

    def restore_tree(self, section: str) -> None:
        """Replace one directory with its recorded copy, or remove it if it did not exist."""
        entry = self.manifest[section]
        target = Path(entry['target'])
        if file_probe.path_exists(target):
            if self.family.plain_copies:
                shutil.rmtree(target)
            else:
                remove_control_tree(target)
        if not entry['existed']:
            return
        if self.family.plain_copies:
            shutil.copytree(self.section(section), target)
        else:
            create_private_directory(target)
            copy_private_tree(self.section(section), target)

    def _copy_back(self, source: Path, target: Path, section: str) -> None:
        from daecore._atomic_file import atomic_copy_file

        if self.family.plain_copies:
            shutil.copy2(source, target)
        elif not atomic_copy_file(source, target):
            raise self.family.error(f'could not restore {_section_words(section)} from rollback')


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
    "RollbackCapture",
    "RollbackSnapshot",
    "RollbackSnapshotFamily",
    "SnapshotLayout",
    "rollback_journal_hash",
    "rollback_preserved_message",
]
