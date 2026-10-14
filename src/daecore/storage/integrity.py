"""Read-only encrypted-store page-integrity observation."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import exception_text

_BREACH_MARKERS = (
    "hmac",
    "cipher_integrity_check",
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


def _is_breach_exception(exc: BaseException) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _BREACH_MARKERS)


def inspect_page_integrity(
    home: Path | str,
    *,
    master_supplier=None,
) -> PageIntegrityReport:
    """Verify every project store without writing breach or ledger state."""
    root = Path(home) / "projects"
    try:
        stores = tuple(
            sorted(
                (
                    child / "store.enc"
                    for child in root.iterdir()
                    if child.is_dir() and (child / "store.enc").is_file()
                ),
                key=lambda path: path.parent.name,
            )
        ) if root.is_dir() else ()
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
    from daecore.storage.database import DB_ERRORS, open_encrypted_db, verify_page_integrity

    verified = 0
    breaches = 0
    transient = 0
    for path in stores:
        connection = None
        try:
            project_key = derive_project_key(bytes(master_key), path.parent.name)
            connection = open_encrypted_db(path, project_key, mode="recovery-ro")
            if verify_page_integrity(connection):
                verified += 1
            else:
                breaches += 1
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


def content_bearing_state(path: Path) -> str:
    """Return ``yes``, ``no``, or ``unknown`` without opening file content."""
    try:
        if not path.exists():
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


def plaintext_wal_residue_paths(home: Path | str) -> tuple[Path, ...]:
    root = Path(home)
    return tuple(
        path
        for queue_root in (root, root / "projects")
        for path in (
            queue_root / "write_queue.wal.jsonl",
            queue_root / "write_queue.wal.wal.deadletter",
        )
    )


def plaintext_auxiliary_residue_paths(home: Path | str) -> tuple[Path, ...]:
    from daecore.paths import retired_plaintext_memory_residues

    root = Path(home)
    historical_forget_files = tuple(
        path
        for snapshot in (root / 'quarantine').glob('pre-forget-*')
        if snapshot.is_dir()
        for path in snapshot.rglob('*')
        if path.is_file()
    )
    return tuple((
        *retired_plaintext_memory_residues(root),
        *historical_forget_files,
    ))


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


def plaintext_residue_paths(home: Path | str, config: Any) -> tuple[Path, ...]:
    """Enumerate the one authoritative set of retired plaintext artifacts."""
    return tuple(
        dict.fromkeys(
            (
                *plaintext_wal_residue_paths(home),
                *plaintext_auxiliary_residue_paths(home),
                *plaintext_index_residue_paths(config),
            )
        )
    )


def inspect_plaintext_residue(
    home: Path | str,
    config: Any,
    *,
    serving_probe: Callable[[Any], tuple[str, str | None]] = (
        serving_index_encryption_probe
    ),
    candidates_supplier: Callable[[Any], Iterable[Path]] | None = None,
    bearing_probe: Callable[[Path], str] = content_bearing_state,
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
            else plaintext_residue_paths(home, config)
        )
    except Exception as exc:  # noqa: BLE001 - unresolved paths are reported as unverified
        candidates = ()
        unverified.append(f"plaintext artifact paths unresolved ({exception_text.error_kind(exc)})")
    for path in candidates:
        bearing = bearing_probe(Path(path))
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
    "inspect_plaintext_residue",
    "plaintext_auxiliary_residue_paths",
    "plaintext_index_residue_paths",
    "plaintext_residue_paths",
    "plaintext_wal_residue_paths",
    "serving_index_encryption_probe",
]
