"""Whether a master key opens the encrypted files a Daecore home already holds."""
from __future__ import annotations

import hashlib
import logging
import threading
import time
from contextlib import nullcontext
from pathlib import Path

from daecore import exception_text
from daecore.security.key_material._artifacts import (
    ERASURE,
    INDEX,
    META,
    TRANSFER,
    content_present,
    home_root,
    witnesses,
)
from daecore.security.key_material._derivation import (
    derive_erasure_ledger_key,
    derive_index_key,
    derive_meta_key,
    derive_project_key,
    derive_transfer_key,
)
from daecore.security.key_material._errors import (
    KeyMaterialBusyError,
    KeyMaterialUnavailableError,
)

_LOG = logging.getLogger(__name__)
_FAMILY_KEYS = {
    META: derive_meta_key,
    ERASURE: derive_erasure_ledger_key,
    INDEX: derive_index_key,
    TRANSFER: derive_transfer_key,
}
_proof_lock = threading.Lock()
_proved: set[tuple[str, str]] = set()


def _key_for(master: bytes, family: str) -> bytes:
    derive = _FAMILY_KEYS.get(family)
    return derive_project_key(master, family) if derive is None else derive(master)


def proves_ciphertext(home: Path, candidate: bytes, config=None, *, deadline: float | None = None) -> bool:
    """Whether ``candidate`` opens one of this home's encrypted files. Without any, nothing contradicts it.

    Every file is tried, because the newest index can be a torn build that opens for nobody. A yes is remembered
    per home, key and state of the files, so a process pays for the check once.
    """
    found = witnesses(home, config)
    if not found:
        # A sealed provider artifact is material, not a proof witness. It is
        # safe by itself. Unknown or uninspectable content ciphertext is not.
        return not content_present(home, config)
    fingerprint = _fingerprint(home, candidate, found)
    with _proof_lock:
        if fingerprint in _proved:
            return True
    if not _any_opens(home, candidate, found, deadline):
        return False
    with _proof_lock:
        _proved.add(fingerprint)
    return True


def _fingerprint(home: Path, candidate: bytes, found: list[tuple[Path, str]]) -> tuple[str, str]:
    """The files and the candidate that one verdict is about, without keeping the candidate."""
    stamps: list[tuple[str, int, int]] = []
    for path, _family in found:
        try:
            seen = path.stat()
        except OSError:
            stamps.append((str(path), -1, -1))  # It disappeared since it was listed. Opening it decides nothing.
        else:
            stamps.append((str(path.resolve(strict=False)), seen.st_size, seen.st_mtime_ns))
    digest = hashlib.sha256(bytes(candidate) + repr(stamps).encode('utf-8', errors='surrogateescape'))
    return str(home), digest.hexdigest()


def _any_opens(home: Path, candidate: bytes, found: list[tuple[Path, str]], deadline: float | None) -> bool:
    _require_driver()
    unavailable: tuple[Path, BaseException] | None = None
    for path, family in found:
        if deadline is not None and time.monotonic() >= deadline:
            unavailable = path, TimeoutError('key witness observation budget exhausted')
            break
        opened, trouble = _opens(home, path, family, candidate, deadline)
        if opened:
            return True
        if trouble is not None:
            unavailable = path, trouble
    if unavailable is not None:
        raise _busy(unavailable[0]) from unavailable[1]
    return False


def _require_driver() -> None:
    from daecore.storage.database import EncryptedDbUnavailable, require_storage_driver

    try:
        require_storage_driver()
    except EncryptedDbUnavailable as exc:
        raise KeyMaterialUnavailableError(str(exc)) from exc


def _busy(path: Path) -> KeyMaterialBusyError:
    return KeyMaterialBusyError(f'{path} cannot be read right now, perhaps because another program uses it; try again')


def _not_readable_now(exc: BaseException) -> bool:
    """Whether an open failed because of another program or this computer, so that it says nothing about the key."""
    from daecore.storage.database import is_database_interruption
    from daecore.storage.integrity import is_machine_fault

    return isinstance(exc, OSError) or is_database_interruption(exc) or is_machine_fault(exc)


def _opens(
    home: Path, path: Path, family: str, candidate: bytes, deadline: float | None,
) -> tuple[bool, BaseException | None]:
    """Whether the candidate opens this file, and what kept the file from being asked, if anything did."""
    from daecore._exclusive_lock import LockHeldError
    from daecore.operation_files.results import WorkError
    from daecore.operation_files.work_area import WorkArea
    from daecore.storage.database import open_encrypted_db

    lease = WorkArea(home).read_payload(path.parent.parent, witness=True) if family == TRANSFER else nullcontext()
    opened, trouble = False, None
    try:
        with lease:
            try:
                connection = open_encrypted_db(path, _key_for(candidate, family), mode='recovery-ro', deadline=deadline)
            except Exception as exc:  # noqa: BLE001 — a torn witness may open for nobody
                if _not_readable_now(exc):
                    trouble = exc
            else:
                opened = True
                _close(connection)
    except (LockHeldError, WorkError, OSError) as exc:
        if not opened:
            return False, exc
        _LOG.warning('key witness lease cleanup failed (%s)', exception_text.type_name(exc))
    return opened, trouble


def _close(connection) -> None:
    try:
        connection.close()
    except Exception as exc:  # noqa: BLE001 — the page read already proved the key
        _LOG.warning('key witness connection cleanup failed (%s)', exception_text.type_name(exc))


def validate_master(master_key: bytes, config=None, *, home: Path | None = None) -> None:
    """Prove that this home's encrypted files accept ``master_key`` before the daemon serves content.

    A wrong key or a corrupt store locks Daecore like a missing key. An index is a copy that can be built again, so a
    damaged one is never the key's fault. It decides only where nothing else is encrypted.
    """
    from daecore.storage.database import open_encrypted_db

    root = home_root(home)
    found = witnesses(root, config)
    if found:
        _require_driver()
    deciding = [(path, family) for path, family in found if family != INDEX]
    if found and not deciding and not _any_opens(root, master_key, found, None):
        raise _rejected('no index file opens with it')
    for path, family in deciding:
        try:
            open_encrypted_db(path, _key_for(master_key, family), mode='recovery-ro').close()
        except Exception as exc:
            raise (_busy(path) if _not_readable_now(exc) else _rejected(exception_text.reason(exc))) from exc


def _rejected(why: str) -> KeyMaterialUnavailableError:
    return KeyMaterialUnavailableError(
        'an existing encrypted content artifact rejected the resolved '
        f'master key ({why}); starting without the '
        'content plane. Check the configured key provider and encrypted '
        'artifacts, then run `daecore doctor`.'
    )
