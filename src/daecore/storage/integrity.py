"""Read-only encrypted-store page-integrity observation."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe

_BREACH_MARKERS = (
    "hmac",
    "file is not a database",
    "decryption failed",
    "key verification failed",
)


@dataclass(frozen=True, slots=True)
class PageIntegrityReport:
    store_count: int
    verified_count: int
    breach_count: int
    transient_count: int
    key_available: bool
    strong_key_tier: bool
    #: Stores whose pages are sealed whole while their structure or rows are broken.
    damaged_count: int = 0


#: What SQLite reports for the machine rather than the file: memory, disk access, disk space, opening.
_MACHINE_FAULTS = frozenset({
    sqlite3.SQLITE_NOMEM, sqlite3.SQLITE_IOERR, sqlite3.SQLITE_FULL, sqlite3.SQLITE_CANTOPEN,
})


def is_machine_fault(exc: BaseException | None) -> bool:
    """Whether SQLite blamed the machine, in this error or the one it wraps."""
    while exc is not None:
        if (getattr(exc, 'sqlite_errorcode', 0) or 0) & 0xff in _MACHINE_FAULTS:
            return True
        exc = exc.__cause__
    return False


def _is_breach_exception(exc: BaseException) -> bool:
    message = str(exc).lower()
    return not is_machine_fault(exc) and any(marker in message for marker in _BREACH_MARKERS)


def _page_seals_hold(path: Path, key: bytes) -> bool:
    """Whether every page in a store's file still matches its seal."""
    from daecore.storage.database import (
        EncryptedDbUnavailable,
        open_encrypted_db,
        verify_page_integrity,
    )

    with closing(open_encrypted_db(path, key, mode="recovery-ro")) as connection:
        try:
            return verify_page_integrity(connection)
        except EncryptedDbUnavailable:
            return False


def _readers_see_damage(path: Path, key: bytes) -> bool:
    """Whether SQLite's own read of a whole store fails.

    It checks the seal of every page that holds data, from the write log where
    that is newer, then the structure and the rules of every row. Real damage
    has no reliable code of its own, so everything counts except a busy or
    cancelled read and a fault of the machine, which stay errors.
    """
    from daecore.sqlite_identity import DatabaseIntegrityError, require_database_integrity
    from daecore.storage.database import DB_ERRORS, is_database_interruption, open_encrypted_db

    with closing(open_encrypted_db(path, key, mode="recovery-ro")) as connection:
        try:
            require_database_integrity(connection)
        except (DatabaseIntegrityError, *DB_ERRORS) as exc:
            if is_database_interruption(exc) or is_machine_fault(exc):
                raise
            return True
    return False


def inspect_page_integrity(home: Path | str, *, master_supplier=None) -> PageIntegrityReport:
    """Read every project store whole without writing breach or ledger state.

    Only a store that SQLite cannot read can be a breach, and only when its
    page seals fail too. The seals alone decide nothing: they are checked in
    the file beneath SQLite, so they also fail on a page a checkpoint is
    writing, a page a newer write-log frame replaces and a free page, none of
    which reaches a reader.
    """
    root = Path(home) / "projects"
    try:
        stores = tuple(
            sorted(
                (
                    child / "store.enc"
                    for child in root.iterdir()
                    if file_probe.path_is_dir(child) and file_probe.path_is_file(child / "store.enc")
                ),
                key=lambda path: path.parent.name,
            )
        ) if file_probe.path_is_dir(root) else ()
    except OSError:
        return PageIntegrityReport(0, 0, 0, 1, False, False)
    if not stores:
        return PageIntegrityReport(0, 0, 0, 0, True, True)

    if master_supplier is None:
        from daecore.security.key_material import resolve_master

        def master_supplier():
            return resolve_master(home=Path(home))
    try:
        master = master_supplier()
    except Exception:  # noqa: BLE001 - an unavailable key leaves the report unverified
        return PageIntegrityReport(len(stores), 0, 0, 0, False, False)
    master_key = getattr(master, "key", None)
    strong = bool(getattr(master, "strong", False))
    if not isinstance(master_key, bytes | bytearray) or len(master_key) != 32:
        return PageIntegrityReport(len(stores), 0, 0, 0, False, strong)
    if not strong:
        return PageIntegrityReport(len(stores), 0, 0, 0, True, False)

    from daecore.security.key_material import derive_project_key

    verified = 0
    breaches = 0
    transient = 0
    damaged = 0
    for path in stores:
        try:
            project_key = derive_project_key(bytes(master_key), path.parent.name)
            if not _readers_see_damage(path, project_key):
                verified += 1
            elif _page_seals_hold(path, project_key):
                damaged += 1
            else:
                breaches += 1
        except Exception as exc:  # noqa: BLE001 - driver exception classes vary by platform
            if _is_breach_exception(exc):
                breaches += 1
            else:
                transient += 1
    return PageIntegrityReport(
        len(stores),
        verified,
        breaches,
        transient,
        True,
        True,
        damaged,
    )


def pages_proven_intact(home: Path | str, *, master_supplier=None) -> bool:
    """Whether at least one store exists and SQLite reads every store without damage."""
    report = inspect_page_integrity(home, master_supplier=master_supplier)
    return report.store_count > 0 and report.verified_count == report.store_count


def content_bearing_state(path: Path) -> str:
    """Return ``yes``, ``no``, or ``unknown`` without opening file content."""
    try:
        if not file_probe.path_exists(path):
            return "no"
        return "yes" if path.stat().st_size > 0 else "no"
    except OSError:
        return "unknown"


def serving_index_encryption_probe(config: Any) -> tuple[str, str | None]:
    """Prove the live serving snapshot is ciphertext and read-only openable."""
    index_path = getattr(config, "index_path", None)
    if index_path is None:
        return "clean", None
    try:
        from daecore.storage.index.pointer import resolve_index_path

        resolved = resolve_index_path(Path(index_path))
    except Exception:  # noqa: BLE001 - a pointer failure is reported as an unverifiable subject
        resolved = Path(index_path)
    bearing = content_bearing_state(resolved)
    if bearing == "no":
        return "clean", None
    if bearing == "unknown":
        return "unknown", f"serving index unreadable: {resolved}"

    from daecore.storage.index.key import is_plaintext_sqlite

    if is_plaintext_sqlite(resolved):
        return "exposed", str(resolved)
    try:
        from daecore.storage.index.connections import open_db_readonly

        connection = open_db_readonly(resolved, allow_wal=True)
    except Exception as exc:  # noqa: BLE001 - an index that cannot be opened is reported unverified
        return (
            "unknown",
            f"serving index could not be opened: {resolved} ({exception_text.error_kind(exc)})",
        )
    connection.close()
    return "clean", None


__all__ = [
    "PageIntegrityReport",
    "content_bearing_state",
    "inspect_page_integrity",
    "is_machine_fault",
    "pages_proven_intact",
    "serving_index_encryption_probe",
]
