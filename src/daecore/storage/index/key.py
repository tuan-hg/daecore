"""Key and cutover policy for the installation-global retrieval index."""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from daecore import exception_text, file_probe

SQLITE_HEADER = b'SQLite format 3\x00'


class IndexKeyUnavailable(RuntimeError):
    """The encrypted index is expected but the master key cannot be resolved."""


class PlaintextIndexAfterEncryptionError(RuntimeError):
    """A plaintext index was found after irreversible encrypted cutover."""


_cache_lock = threading.RLock()
_key_cache: dict[str, bytes] = {}


def is_plaintext_sqlite(path: str | Path) -> bool:
    path = Path(path)
    try:
        with path.open('rb') as handle:
            return handle.read(len(SQLITE_HEADER)) == SQLITE_HEADER
    except OSError:
        return False


def superseded_plaintext_index_artifacts(
    base: str | Path, *, active: str | Path,
) -> list[Path]:
    """Non-serving plaintext index artifacts of the logical ``base``.

    The one candidate set every plaintext-at-rest surface must agree on —
    the bare base and every ``.gen-*`` generation — excluding the actively-served file, keeping only
    extant files with a plaintext SQLite header. Sidecar (``-wal``/``-shm``)
    handling stays with the caller: doctor reports them independently, while
    this probe counts only the databases.
    """
    base = Path(base)
    active = Path(active).resolve(strict=False)
    candidates = [base, *file_probe.path_glob(base.parent, base.name + '.gen-*')]
    return [
        candidate
        for candidate in candidates
        if candidate.resolve(strict=False) != active
        and file_probe.path_is_file(candidate)
        and is_plaintext_sqlite(candidate)
    ]


def orphaned_plaintext_index_sidecars(
    base: str | Path, *, active: str | Path,
) -> list[Path]:
    """Superseded ``-wal``/``-shm`` sidecars, independent of their parent database.

    A sidecar carries no SQLite header, so its parent supplies the only format
    evidence. Sidecars beside a non-empty, non-plaintext (encrypted) parent
    are not plaintext residue; SQLCipher protects WAL pages and ``-shm`` is
    WAL-index metadata. A missing, empty, unreadable, or positively plaintext
    parent cannot clear the sidecar, so the inventory remains fail-closed for
    crash-orphaned files. Excludes the active generation's own sidecars.
    """
    base = Path(base)
    active = Path(active).resolve(strict=False)
    fixed_stems = [base]
    out: list[Path] = []

    def _verified_non_plaintext_parent(stem: Path) -> bool:
        try:
            return (
                file_probe.path_is_file(stem)
                and stem.stat().st_size > 0
                and not is_plaintext_sqlite(stem)
            )
        except OSError:
            return False

    for stem in fixed_stems:
        if stem.resolve(strict=False) == active:
            continue
        if _verified_non_plaintext_parent(stem):
            continue
        for suffix in ('-wal', '-shm'):
            sidecar = Path(str(stem) + suffix)
            if file_probe.path_is_file(sidecar):
                out.append(sidecar)
    for suffix in ('-wal', '-shm'):
        for sidecar in file_probe.path_glob(base.parent, base.name + '.gen-*' + suffix):
            stem = Path(str(sidecar)[:-len(suffix)])
            if stem.resolve(strict=False) == active:
                continue
            if _verified_non_plaintext_parent(stem):
                continue
            out.append(sidecar)
    return out


def plain_sqlite_can_read(path: str | Path) -> bool:
    """Adversarial proof that an artifact is readable without the index key."""
    resolved = Path(path).resolve(strict=False)
    uri = resolved.as_uri() + '?mode=ro&immutable=1'
    conn = sqlite3.connect(uri, uri=True)
    try:
        try:
            conn.execute('SELECT name FROM sqlite_master LIMIT 1').fetchone()
        except sqlite3.DatabaseError:
            return False
        return True
    finally:
        conn.close()


def resolve_index_key(
    *, index_path: Path | None = None, home_dir: Path | None = None, deadline: float | None = None,
) -> bytes:
    """Resolve and cache the domain-separated global index key, get-only."""
    from daecore.paths import home

    resolved_home = home() if home_dir is None else Path(home_dir)
    resolved_index = None if index_path is None else Path(index_path)
    cache_key = '|'.join((
        str(resolved_home.resolve(strict=False)),
        '' if resolved_index is None else str(resolved_index.resolve(strict=False)),
    ))
    if not _cache_lock.acquire(timeout=-1 if deadline is None else max(0, deadline - time.monotonic())):
        raise TimeoutError('index key observation waits for another key provider call')
    try:
        cached = _key_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            from daecore.security.key_material import (
                derive_index_key,
                resolve_master,
            )

            key_config = (
                None
                if resolved_index is None
                else SimpleNamespace(index_path=resolved_index)
            )
            derived = derive_index_key(
                    resolve_master(config=key_config, home=resolved_home, deadline=deadline).key
            )
        except IndexKeyUnavailable:
            raise
        except Exception as exc:
            raise IndexKeyUnavailable(
                'F-encstore-index-key-decrypt-fail: cannot resolve the master '
                f'key for the encrypted retrieval index ({exception_text.reason(exc)}).'
            ) from exc
        _key_cache[cache_key] = derived
        return derived
    finally:
        _cache_lock.release()


def key_for_open(*, logical_base: Path, resolved_path: Path, deadline: float | None = None) -> bytes:
    """Return the mandatory key and refuse any plaintext index artifact."""
    if file_probe.path_exists(resolved_path):
        try:
            empty = resolved_path.stat().st_size == 0
        except OSError:
            empty = False
        if empty:
            raise PlaintextIndexAfterEncryptionError(
                f'{resolved_path} is an empty/plain index artifact; '
                'the current runtime accepts encrypted generations only'
            )
        if is_plaintext_sqlite(resolved_path):
            raise PlaintextIndexAfterEncryptionError(
                f'{resolved_path} has a plaintext SQLite header; '
                'the current runtime accepts encrypted generations only'
            )
    return resolve_index_key(index_path=logical_base, deadline=deadline)


def clear_index_key_cache() -> None:
    """Clear process key material (shutdown and isolated-test helper)."""
    with _cache_lock:
        _key_cache.clear()


__all__ = [
    'IndexKeyUnavailable',
    'PlaintextIndexAfterEncryptionError',
    'clear_index_key_cache',
    'is_plaintext_sqlite',
    'key_for_open',
    'orphaned_plaintext_index_sidecars',
    'plain_sqlite_can_read',
    'resolve_index_key',
    'superseded_plaintext_index_artifacts',
]
