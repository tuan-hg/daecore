"""Key and cutover policy for the installation-global retrieval index."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

SQLITE_HEADER = b'SQLite format 3\x00'
INDEX_ENCRYPTION_MARKER_SUFFIX = '.encrypted.json'


class IndexKeyUnavailable(RuntimeError):
    """The encrypted index is expected but the master key cannot be resolved."""


class PlaintextIndexAfterEncryptionError(RuntimeError):
    """A plaintext index was found after irreversible encrypted cutover."""


_cache_lock = threading.RLock()
_key_cache: dict[str, bytes] = {}


def index_activation_marker(base: str | Path) -> Path:
    base = Path(base)
    return base.with_name(base.name + INDEX_ENCRYPTION_MARKER_SUFFIX)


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
    handling stays with the caller: doctor reports them, the migration purge
    deletes them, the gap probe counts only the databases.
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


def index_encryption_expected(base: str | Path | None = None) -> bool:
    """Whether a new index artifact must be encrypted.

    The ECS home marker is the normal signal. The index-specific marker is
    stronger: once published, even an environment/config downgrade cannot
    authorize a plaintext index. The environment override supports isolated
    bootstrap and tests before the home marker exists.
    """
    if base is not None and index_activation_marker(base).exists():
        return True
    raw = os.environ.get('DAECORE_ENCRYPT_AT_REST')
    if raw is not None:
        return raw.strip().lower() in {'1', 'true', 'yes', 'on'}
    from daecore.memory.store import ECS_MARKER_FILENAME
    from daecore.paths import home

    return (home() / ECS_MARKER_FILENAME).exists()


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


def key_for_open(*, logical_base: Path, resolved_path: Path) -> bytes | None:
    """Return the key for one open, or None for a permitted legacy plaintext."""
    marker_present = index_activation_marker(logical_base).exists()
    if resolved_path.exists():
        try:
            empty = resolved_path.stat().st_size == 0
        except OSError:
            empty = False
        if empty:
            if marker_present:
                raise PlaintextIndexAfterEncryptionError(
                    f'encrypted-index marker exists at '
                    f'{index_activation_marker(logical_base)}, but {resolved_path} '
                    'is an empty/plain artifact; refusing plaintext fallback.'
                )
            return (
                resolve_index_key()
                if index_encryption_expected(logical_base)
                else None
            )
        if is_plaintext_sqlite(resolved_path):
            if marker_present:
                raise PlaintextIndexAfterEncryptionError(
                    f'encrypted-index marker exists at '
                    f'{index_activation_marker(logical_base)}, but {resolved_path} '
                    'has a plaintext SQLite header; refusing plaintext fallback.'
                )
            return None
        return resolve_index_key()
    return resolve_index_key() if index_encryption_expected(logical_base) else None


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temp.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(payload, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    # Late import: index_generations imports this module inside functions;
    # a module-level import here would create a cycle. The bounded retry
    # absorbs transient Windows sharing violations on the marker replace.
    from daecore.storage.index_generations import _replace_with_retry
    _replace_with_retry(temp, path)
    if os.name != 'nt':
        try:
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass


def mark_index_encrypted(base: str | Path, *, generation: int | None = None) -> Path:
    marker = index_activation_marker(base)
    _atomic_json(marker, {
        'schema': 1,
        'state': 'active',
        'activated_at': time.time(),
        'generation': generation,
    })
    return marker


def clear_index_key_cache() -> None:
    """Clear process key material (shutdown and isolated-test helper)."""
    with _cache_lock:
        _key_cache.clear()


__all__ = [
    'INDEX_ENCRYPTION_MARKER_SUFFIX',
    'IndexKeyUnavailable',
    'PlaintextIndexAfterEncryptionError',
    'clear_index_key_cache',
    'index_activation_marker',
    'index_encryption_expected',
    'is_plaintext_sqlite',
    'key_for_open',
    'mark_index_encrypted',
    'orphaned_plaintext_index_sidecars',
    'plain_sqlite_can_read',
    'resolve_index_key',
    'superseded_plaintext_index_artifacts',
]
