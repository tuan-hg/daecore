"""Key and cutover policy for the installation-global retrieval index."""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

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
    the bare base, legacy ``.bak`` / ``.rebuild`` siblings, and every
    ``.gen-*`` generation — excluding the actively-served file, keeping only
    extant files with a plaintext SQLite header. Sidecar (``-wal``/``-shm``)
    handling stays with the caller: doctor reports them independently, while
    this probe counts only the databases.
    """
    base = Path(base)
    active = Path(active).resolve(strict=False)
    candidates = [
        base,
        base.with_suffix(base.suffix + '.bak'),
        base.with_name(base.name + '.rebuild'),
        *base.parent.glob(base.name + '.gen-*'),
    ]
    return [
        candidate
        for candidate in candidates
        if candidate.resolve(strict=False) != active
        and candidate.is_file()
        and is_plaintext_sqlite(candidate)
    ]


def orphaned_plaintext_index_sidecars(
    base: str | Path, *, active: str | Path,
) -> list[Path]:
    """Superseded ``-wal``/``-shm`` sidecars, independent of their parent database.

    A sidecar carries no SQLite header, so ``is_plaintext_sqlite`` cannot
    confirm it and :func:`superseded_plaintext_index_artifacts` never reports
    it once its parent database is gone -- exactly the state left behind when
    a database is unlinked before its sidecars. The fixed-name candidates
    (bare base, ``.bak``, ``.rebuild``) are checked for a sidecar directly;
    ``.gen-*`` sidecars are found by globbing the sidecar suffix itself
    rather than by first locating a surviving generation database, so a
    vanished ``.gen-NNNN`` file cannot hide its still-present sidecar from
    the next probe. Excludes the actively-served generation's own sidecars.
    """
    base = Path(base)
    active = Path(active).resolve(strict=False)
    fixed_stems = [
        base,
        base.with_suffix(base.suffix + '.bak'),
        base.with_name(base.name + '.rebuild'),
    ]
    out: list[Path] = []
    for stem in fixed_stems:
        if stem.resolve(strict=False) == active:
            continue
        for suffix in ('-wal', '-shm'):
            sidecar = Path(str(stem) + suffix)
            if sidecar.is_file():
                out.append(sidecar)
    for suffix in ('-wal', '-shm'):
        for sidecar in base.parent.glob(base.name + '.gen-*' + suffix):
            stem = Path(str(sidecar)[:-len(suffix)])
            if stem.resolve(strict=False) == active:
                continue
            out.append(sidecar)
    return out


def plain_sqlite_can_read(path: str | Path) -> bool:
    """Adversarial proof that an artifact is readable without the index key."""
    resolved = Path(path).resolve(strict=False)
    uri = f'file:{resolved.as_posix()}?mode=ro&immutable=1'
    conn = sqlite3.connect(uri, uri=True)
    try:
        try:
            conn.execute('SELECT name FROM sqlite_master LIMIT 1').fetchone()
        except sqlite3.DatabaseError:
            return False
        return True
    finally:
        conn.close()


def resolve_index_key() -> bytes:
    """Resolve and cache the domain-separated global index key, get-only."""
    from daecore.paths import home

    cache_key = str(home().resolve(strict=False))
    with _cache_lock:
        cached = _key_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            from daecore.security import sqlcipher_keystore as keystore
            from daecore.security.keys import derive_index_key

            verdict = keystore.resolve_key(
                encryption_required=True,
                create=False,
                existing_store=True,
            )
            if verdict.key is None:
                raise IndexKeyUnavailable(
                    'F-encstore-index-key-decrypt-fail: the keystore returned '
                    'no master key for the encrypted retrieval index.'
                )
            derived = derive_index_key(verdict.key)
        except IndexKeyUnavailable:
            raise
        except Exception as exc:
            raise IndexKeyUnavailable(
                'F-encstore-index-key-decrypt-fail: cannot resolve the master '
                f'key for the encrypted retrieval index ({type(exc).__name__}: {exc}).'
            ) from exc
        _key_cache[cache_key] = derived
        return derived


def key_for_open(*, logical_base: Path, resolved_path: Path) -> bytes:
    """Return the mandatory key and refuse any plaintext index artifact."""
    _ = logical_base
    if resolved_path.exists():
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
    return resolve_index_key()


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
