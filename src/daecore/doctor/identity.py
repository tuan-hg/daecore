"""Content-free identity pin for one Doctor observation subject."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import platform
import stat as stat_module
import sys
from pathlib import Path

from daecore import exception_text, file_probe
from daecore.assurance.campaign import sqlite_wal_identity
from daecore.file_hash import sha256_file

_SMALL_FILE_LIMIT = 4 * 1024 * 1024


def _digest_file(path: Path) -> str | None:
    try:
        stat = path.stat()
        if not stat_module.S_ISREG(stat.st_mode) or stat.st_size > _SMALL_FILE_LIMIT:
            return None
        return sha256_file(path)
    except OSError:
        return None


def _file_identity(path: Path, *, content: bool = False, follow_symlinks: bool = True) -> dict[str, object]:
    try:
        stat = path.stat() if follow_symlinks else path.lstat()
    except FileNotFoundError:
        return {"state": "absent"}
    except OSError as exc:
        return {"state": "unreadable", "error": exception_text.type_name(exc)}
    if stat_module.S_ISREG(stat.st_mode):
        kind = "file"
    elif stat_module.S_ISDIR(stat.st_mode):
        kind = "directory"
    else:
        kind = "other"
    value: dict[str, object] = {
        "state": kind,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "file_id": [stat.st_dev, stat.st_ino],
    }
    if content:
        value["sha256"] = _digest_file(path)
    if file_probe.path_is_symlink(path):
        try:
            target = os.readlink(path)
        except OSError as exc:
            value["link"] = exception_text.type_name(exc)
        else:
            value["link_sha256"] = hashlib.sha256(
                os.fsencode(target)
            ).hexdigest()
    return value


class SubjectIdentity:
    """Pin authorities whose change would mix two system revisions."""

    def __init__(
        self,
        home: Path | str,
        *,
        catalog_digest: str,
        master_key: bytes | None,
        key_backend: str,
        index_base: Path | str,
    ) -> None:
        self._home = Path(home)
        self._catalog_digest = catalog_digest
        self._key_identity = None if master_key is None else hmac.new(
            bytes(master_key),
            b"daecore.deep.subject-key.v1",
            hashlib.sha256,
        ).hexdigest()
        self._key_backend = str(key_backend)
        self._index_base = Path(index_base)
        # Each capture's parts, by its digest, so a voided scan can name what moved.
        self._parts: dict[str, dict[str, str]] = {}

    def changes(self, before: str, after: str) -> tuple[str, ...]:
        """The names of the parts that differ between two captures this identity took."""
        first, second = self._parts.get(before), self._parts.get(after)
        if first is None or second is None:
            return ()
        return tuple(sorted(name for name in first.keys() | second.keys() if first.get(name) != second.get(name)))

    def capture(self) -> str:
        from daecore import __file__ as package_file
        from daecore import __version__
        from daecore.storage.index.generations import capture_generation_snapshot
        from daecore.storage.index.pointer import pointer_path

        projects: list[dict[str, object]] = []
        projects_root = self._home / "projects"
        try:
            stores = sorted(file_probe.path_glob(projects_root, "*/store.enc"), key=lambda item: item.parent.name)
        except OSError as exc:
            projects.append({"state": "unreadable", "error": exception_text.type_name(exc)})
        else:
            for path in stores:
                projects.append(
                    {
                        "project_ref": hashlib.sha256(
                            path.parent.name.encode("utf-8", errors="surrogatepass")
                        ).hexdigest(),
                        "file": _file_identity(path),
                        "wal": sqlite_wal_identity(
                            path.with_name(path.name + "-wal")
                        ),
                    }
                )

        try:
            generation = capture_generation_snapshot(self._index_base)
            generation_identity: dict[str, object] = {
                "generation": generation.generation,
                "token": list(generation.token),
                "served": _file_identity(generation.path),
                "served_wal": sqlite_wal_identity(
                    generation.path.with_name(generation.path.name + "-wal")
                ),
            }
        except Exception as exc:  # noqa: BLE001 - identity must represent malformed authority too
            generation_identity = {
                "state": "invalid",
                "error": exception_text.type_name(exc),
                "pointer": _file_identity(pointer_path(self._index_base), content=True),
            }

        meta = self._home / "meta.enc"
        material = {
            "schema": "daecore.deep-subject.v2",
            "runtime": {
                "daecore_version": str(__version__),
                "python": platform.python_version(),
                "executable_identity": hashlib.sha256(
                    os.fsencode(Path(sys.executable).resolve(strict=False))
                ).hexdigest(),
                "package": _file_identity(Path(package_file), content=True),
                "current_pointer": _file_identity(
                    self._home / "runtime" / "current",
                    content=True,
                ),
            },
            "configuration": _file_identity(
                self._home / "daecore.toml",
                content=True,
            ),
            "workspace_registry": _file_identity(
                self._home / "workspaces.toml",
                content=True,
            ),
            "retired_workspace_registry": _file_identity(
                self._home / "config.toml", follow_symlinks=False,
            ),
            "catalog_digest": self._catalog_digest,
            "key": {
                "backend": self._key_backend,
                "identity": self._key_identity,
            },
            "meta_store": {
                "main": _file_identity(meta),
                "wal": sqlite_wal_identity(meta.with_name(meta.name + "-wal")),
            },
            "project_stores": projects,
            "generation": generation_identity,
        }
        digest = _digest(material)
        self._parts[digest] = {name: _digest(part) for name, part in material.items()}
        return digest


def _digest(material: object) -> str:
    encoded = json.dumps(
        material,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = ["SubjectIdentity"]
