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

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def rollback_journal_hash(manifest: dict[str, Any]) -> str:
    """Seal every manifest field except the hash slot itself."""
    fields = dict(manifest)
    fields.pop('journal_hash', None)
    payload = json.dumps(
        fields,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    ).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class RollbackSnapshotFamily:
    """One operation's rollback-snapshot naming, binding, and error surface."""

    label: str
    operation_type: str
    error: type[Exception]

    def rollback_dir_path(self, root: Path, journal_id: str) -> Path:
        normalized = str(journal_id).strip()
        if not normalized or any(
            ch not in '0123456789abcdef' for ch in normalized
        ):
            raise self.error(f'{self.label} journal id is invalid')
        return root / f'{self.label}-{normalized}.rollback'

    def snapshot_sha256(self, snapshot_root: Path) -> str:
        """Digest the complete snapshot tree without following symlinks."""
        if snapshot_root.is_symlink() or not snapshot_root.is_dir():
            raise self.error(
                f'{self.label} recovery snapshot root is not a real directory'
            )
        digest = hashlib.sha256()
        entries = sorted(
            snapshot_root.rglob('*'),
            key=lambda path: path.relative_to(snapshot_root).as_posix(),
        )
        if not entries:
            raise self.error(f'{self.label} recovery snapshot is empty')
        for path in entries:
            relative = path.relative_to(snapshot_root).as_posix().encode('utf-8')
            digest.update(len(relative).to_bytes(8, 'big'))
            digest.update(relative)
            if path.is_symlink():
                digest.update(b'L')
                target = os.fsencode(os.readlink(path))
                digest.update(len(target).to_bytes(8, 'big'))
                digest.update(target)
            elif path.is_dir():
                # Directory markers bind empty directories and distinguish a
                # real directory from a link or file at the same path.
                digest.update(b'D')
            elif path.is_file():
                digest.update(b'F')
                size = path.stat().st_size
                digest.update(size.to_bytes(8, 'big'))
                file_digest = hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        file_digest.update(block)
                digest.update(file_digest.digest())
            else:
                raise self.error(
                    f'{self.label} recovery snapshot contains an unsupported path'
                )
        return digest.hexdigest()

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
        manifest_path = snapshot_root / 'manifest.json'
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise self.error(
                f'{self.label} recovery journal is unreadable'
            ) from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get('schema_version') != 1
            or manifest.get('operation_type') != self.operation_type
            or manifest.get('journal_id') != journal_id
            or manifest.get('journal_hash') != rollback_journal_hash(manifest)
        ):
            raise self.error(f'{self.label} recovery journal is invalid')
        return manifest


__all__ = [
    'RollbackSnapshotFamily',
    'rollback_journal_hash',
]
