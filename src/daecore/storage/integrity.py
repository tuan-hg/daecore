"""Read-only encrypted-store page-integrity observation."""
from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable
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


@dataclass(frozen=True, slots=True)
class PlaintextResidueReport:
    """Transient path-level census; callers persist counts, never paths."""

    exposed_paths: tuple[Path, ...]
    unverified_reasons: tuple[str, ...]

    @property
    def exposure_count(self) -> int:
        return len(self.exposed_paths)

    @property
    def unverified_count(self) -> int:
        return len(self.unverified_reasons)


#: What SQLite reports for the machine rather than the file: memory, disk access, disk space, opening.
_MACHINE_FAULTS = frozenset({
    sqlite3.SQLITE_NOMEM, sqlite3.SQLITE_IOERR, sqlite3.SQLITE_FULL, sqlite3.SQLITE_CANTOPEN,
})


def _is_machine_fault(exc: BaseException | None) -> bool:
    """Whether SQLite blamed the machine, in this error or the one it wraps."""
    while exc is not None:
        if (getattr(exc, 'sqlite_errorcode', 0) or 0) & 0xff in _MACHINE_FAULTS:
            return True
        exc = exc.__cause__
    return False


def _is_breach_exception(exc: BaseException) -> bool:
    message = str(exc).lower()
    return not _is_machine_fault(exc) and any(marker in message for marker in _BREACH_MARKERS)


def _page_check_passes(connection: Any) -> bool:
    from daecore.storage.database import EncryptedDbUnavailable, verify_page_integrity

    try:
        return verify_page_integrity(connection)
    except EncryptedDbUnavailable:
        return False


def _readers_see_damage(path: Path, key: bytes) -> bool:
    """Whether SQLite's own read of a store fails.

    The page check reads the file beneath SQLite, so it also fails on a page a
    checkpoint is writing, a page a newer WAL frame replaces and a free page.
    None of those reaches a reader, so only this read can establish a breach.
    Real damage has no reliable code of its own, so everything counts except a
    busy or cancelled read and a fault of the machine, which stay errors.
    """
    from daecore.sqlite_identity import DatabaseIntegrityError, require_database_integrity
    from daecore.storage.database import DB_ERRORS, is_database_interruption, open_encrypted_db

    with closing(open_encrypted_db(path, key, mode="recovery-ro")) as connection:
        try:
            require_database_integrity(connection)
        except (DatabaseIntegrityError, *DB_ERRORS) as exc:
            if is_database_interruption(exc) or _is_machine_fault(exc):
                raise
            return True
    return False


def inspect_page_integrity(
    home: Path | str,
    *,
    master_supplier=None,
    read_every_store: bool = False,
) -> PageIntegrityReport:
    """Verify every project store without writing breach or ledger state.

    ``read_every_store`` has SQLite read every store instead of only one that
    fails the page check. SQLite's read alone decides a breach, so this is what
    proves health, where the page check is the routine search for damage.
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
    from daecore.storage.database import DB_ERRORS, open_encrypted_db

    verified = 0
    breaches = 0
    transient = 0
    for path in stores:
        connection = None
        try:
            project_key = derive_project_key(bytes(master_key), path.parent.name)
            connection = open_encrypted_db(path, project_key, mode="recovery-ro")
            if not read_every_store and _page_check_passes(connection):
                verified += 1
            elif _readers_see_damage(path, project_key):
                breaches += 1
            elif read_every_store:
                verified += 1
            else:
                transient += 1
        except Exception as exc:  # noqa: BLE001 - driver exception classes vary by platform
            if _is_breach_exception(exc):
                breaches += 1
            else:
                transient += 1
        finally:
            if connection is not None:
                try:
                    connection.close()
                except DB_ERRORS:
                    pass
    return PageIntegrityReport(
        len(stores),
        verified,
        breaches,
        transient,
        True,
        True,
    )


def pages_proven_intact(home: Path | str, *, master_supplier=None) -> bool:
    """Whether at least one store exists and SQLite reads every store without damage."""
    report = inspect_page_integrity(home, master_supplier=master_supplier, read_every_store=True)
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


def plaintext_index_residue_paths(config: Any) -> tuple[Path, ...]:
    from daecore.storage.index.key import (
        orphaned_plaintext_index_sidecars,
        superseded_plaintext_index_artifacts,
    )
    from daecore.storage.index.pointer import resolve_index_path

    index_path = getattr(config, "index_path", None)
    if index_path is None:
        return ()
    base = Path(getattr(config, "_doctor_index_base", index_path))
    try:
        active = resolve_index_path(base).resolve(strict=False)
    except Exception:  # noqa: BLE001 - an unresolvable pointer falls back to the base path
        active = base.resolve(strict=False)
    return tuple(
        [*superseded_plaintext_index_artifacts(base, active=active)]
        + [*orphaned_plaintext_index_sidecars(base, active=active)]
    )


def inspect_plaintext_residue(
    config: Any,
    *,
    serving_probe: Callable[[Any], tuple[str, str | None]] = (
        serving_index_encryption_probe
    ),
    candidates_supplier: Callable[[Any], Iterable[Path]] | None = None,
) -> PlaintextResidueReport:
    """Census plaintext exposure without reading or retaining record bodies."""
    exposed: list[Path] = []
    unverified: list[str] = []
    state, detail = serving_probe(config)
    if state == "exposed" and detail is not None:
        exposed.append(Path(detail))
    elif state == "unknown":
        unverified.append(str(detail or "serving index could not be verified"))
    elif state != "clean":
        unverified.append("serving index probe returned an invalid state")

    try:
        candidates = tuple(
            candidates_supplier(config)
            if candidates_supplier is not None
            else plaintext_index_residue_paths(config)
        )
    except Exception as exc:  # noqa: BLE001 - unresolved paths are reported as unverified
        candidates = ()
        unverified.append(f"plaintext artifact paths unresolved ({exception_text.error_kind(exc)})")
    for path in candidates:
        bearing = content_bearing_state(Path(path))
        if bearing == "yes":
            exposed.append(Path(path))
        elif bearing == "unknown":
            unverified.append(f"unreadable: {path}")
        elif bearing != "no":
            unverified.append(f"invalid artifact probe result: {path}")
    return PlaintextResidueReport(
        exposed_paths=tuple(dict.fromkeys(exposed)),
        unverified_reasons=tuple(dict.fromkeys(unverified)),
    )


__all__ = [
    "PageIntegrityReport",
    "PlaintextResidueReport",
    "content_bearing_state",
    "inspect_page_integrity",
    "pages_proven_intact",
    "inspect_plaintext_residue",
    "plaintext_index_residue_paths",
    "serving_index_encryption_probe",
]
