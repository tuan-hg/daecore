"""Generational index files with an atomic pointer flip.

The corpus index is served side-by-side, never replaced in place: each build
writes a fresh generation file (``index.db.gen-0007``) and installs it by
atomically rewriting a tiny pointer file (``index.db.pointer.json``). Readers
resolve the pointer and open the generation it names.

Why generations instead of rename-over-the-live-file: SQLite pairs the
``-wal`` / ``-shm`` sidecars with the database by NAME. Renaming a rebuilt
file over ``index.db`` while another process holds the old database open
leaves the old sidecars on disk; the next open pairs the NEW database with the
STALE sidecars and replays foreign WAL frames into it — "database disk image
is malformed" with no error at swap time. Distinct generation filenames give
each database its own sidecars, so that failure class cannot occur. The same
side-by-side + atomic-flip shape is already daecore's auto-update model for
runtime venvs.

Legacy compatibility: with no pointer file present, every helper resolves to
the bare base path (``index.db``) and behaves exactly as before — the pointer
is only born when a generational build commits. The legacy file is retired by
:func:`prune_generations` once a pointer exists, when no process holds it.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

POINTER_SUFFIX = '.pointer.json'
_GEN_FMT = '.gen-{n:04d}'
_POINTER_SCHEMA = 1
# Current + one predecessor: the predecessor survives one build cycle as the
# instant-rollback artifact and to keep serving any process that opened it
# just before a flip. Everything older is reclaimable.
DEFAULT_KEEP = 2


class IndexIntegrityError(RuntimeError):
    """A built index file failed SQLite's integrity verification."""


@dataclass(frozen=True)
class Pointer:
    generation: int
    path: Path          # absolute path of the generation file
    created_at: float


def pointer_path(base: str | Path) -> Path:
    base = Path(base)
    return base.with_name(base.name + POINTER_SUFFIX)


def generation_path(base: str | Path, generation: int) -> Path:
    base = Path(base)
    return base.with_name(base.name + _GEN_FMT.format(n=generation))


def read_pointer(base: str | Path) -> Pointer | None:
    """The installed generation, or None when unset/invalid/missing on disk.

    A pointer naming a vanished file is treated as absent rather than an
    error: resolution falls back to the legacy base path, and the next build
    re-establishes a valid pointer.
    """
    pp = pointer_path(base)
    try:
        raw = json.loads(pp.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    try:
        generation = int(raw['generation'])
        name = str(raw['filename'])
    except (KeyError, TypeError, ValueError):
        return None
    gen_file = Path(base).with_name(name)
    if not gen_file.exists():
        return None
    return Pointer(
        generation=generation,
        path=gen_file,
        created_at=float(raw.get('created_at', 0.0)),
    )


def resolve_index_path(base: str | Path) -> Path:
    """The file to OPEN for the index logically located at ``base``.

    Pointer present and valid → its generation file; otherwise the base path
    itself (legacy layout, or nothing built yet).
    """
    ptr = read_pointer(base)
    return ptr.path if ptr is not None else Path(base)


def index_exists(base: str | Path) -> bool:
    """Whether a readable index exists at ``base`` under either layout."""
    return resolve_index_path(base).exists()


def begin_generation(base: str | Path) -> Path:
    """Reserve the next generation's target path (cleared of any orphan).

    The returned path is a plain filename the builder writes into; nothing is
    visible to readers until :func:`commit_generation` flips the pointer.
    """
    ptr = read_pointer(base)
    n = (ptr.generation if ptr is not None else 0) + 1
    target = generation_path(base, n)
    for stale in (target, _wal(target), _shm(target)):
        try:
            stale.unlink()
        except FileNotFoundError:
            pass
        except OSError as e:
            raise RuntimeError(
                f'daecore: cannot clear orphan generation file {stale}: {e}'
            ) from e
    return target


def verify_index_file(path: str | Path) -> None:
    """PRAGMA quick_check gate — raise IndexIntegrityError unless 'ok'.

    Build success is claimed only after the artifact itself verifies: the
    2026-07-07 corruption shipped behind an exit-0 refresh, so the exit code
    of the build is explicitly not trusted as the success signal.
    """
    try:
        conn = sqlite3.connect(str(path))
        try:
            row = conn.execute('PRAGMA quick_check').fetchone()
        finally:
            conn.close()
    except sqlite3.Error as e:
        raise IndexIntegrityError(
            f'index verification could not run on {path}: {e}'
        ) from e
    verdict = str(row[0]) if row else '(no result)'
    if verdict != 'ok':
        raise IndexIntegrityError(
            f'index at {path} failed PRAGMA quick_check: {verdict}'
        )


def commit_generation(base: str | Path, built_path: Path) -> Pointer:
    """Verify the built file, then install it with one atomic pointer write.

    The pointer write is whole-file atomic replacement (write ``.tmp.<pid>``,
    fsync, ``os.replace``): a crash at any point leaves either the previous
    pointer or the new one, never a torn file. The previous generation stays
    intact on disk for in-flight readers and one-cycle rollback.
    """
    base = Path(base)
    name = built_path.name
    prefix = base.name + '.gen-'
    if not name.startswith(prefix):
        raise ValueError(f'{built_path} is not a generation of {base}')
    generation = int(name[len(prefix):])
    verify_index_file(built_path)

    pp = pointer_path(base)
    payload = json.dumps({
        'schema': _POINTER_SCHEMA,
        'generation': generation,
        'filename': name,
        'created_at': time.time(),
    })
    tmp = pp.with_name(pp.name + f'.tmp.{os.getpid()}')
    tmp.write_text(payload, encoding='utf-8')
    try:
        fd = os.open(tmp, os.O_RDWR)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass
    _replace_with_retry(tmp, pp)
    return Pointer(generation=generation, path=built_path, created_at=time.time())


def prune_generations(base: str | Path, *, keep: int = DEFAULT_KEEP) -> int:
    """Reclaim superseded generation files; returns the count removed.

    Keeps the ``keep`` newest generations (the pointer's current one always
    survives regardless of numbering). Once a pointer exists the legacy bare
    ``index.db`` and orphaned ``.rebuild`` temps are retired too. Every unlink
    is best-effort: a file held open (Windows sharing violation) is skipped
    silently and reclaimed by a later prune — pruning never blocks or fails a
    build that already committed.
    """
    base = Path(base)
    ptr = read_pointer(base)
    if ptr is None:
        return 0

    removed = 0
    prefix = base.name + '.gen-'
    gens: list[tuple[int, Path]] = []
    for cand in base.parent.glob(base.name + '.gen-*'):
        tail = cand.name[len(prefix):]
        # Sidecars ('0007-wal') and temps fail isdigit — only bare generations pass.
        if tail.isdigit():
            gens.append((int(tail), cand))
    survivors = {g for g, _ in sorted(gens, reverse=True)[:max(keep, 1)]}
    survivors.add(ptr.generation)

    doomed = [p for g, p in gens if g not in survivors]
    # The legacy layout's file + sidecars + any orphaned rename-era temp are
    # superseded the moment a pointer exists.
    doomed.extend([base, base.with_name(base.name + '.rebuild')])
    for victim in doomed:
        for f in (victim, _wal(victim), _shm(victim)):
            try:
                f.unlink()
                removed += 1
            except FileNotFoundError:
                pass
            except OSError:
                pass  # held open — the next prune retries
    return removed


def generation_token(base: str | Path) -> tuple[int, float, int]:
    """Cheap change token for reopen checks: (generation, pointer mtime, size).

    A served process compares this between requests to notice an out-of-process
    flip. The generation number is load-bearing: two distinct generations can
    yield pointer files with identical (mtime, size) — same-length filenames and
    created_at, or coarse-granularity mtimes — so stat alone can miss a flip and
    leave the daemon serving a generation a later prune then deletes. Reading the
    pointer is the same tiny file ``resolve_index_path`` already reads on this
    path. (-1, 0.0, -1) means "no pointer".
    """
    ptr = read_pointer(base)
    if ptr is None:
        return (-1, 0.0, -1)
    try:
        st = pointer_path(base).stat()
    except OSError:
        return (ptr.generation, 0.0, -1)
    return (ptr.generation, st.st_mtime, st.st_size)


_POINTER_REPLACE_RETRIES = 10
_POINTER_REPLACE_BACKOFF_S = 0.05


def _replace_with_retry(src: Path, dst: Path) -> None:
    """``os.replace`` with a bounded retry on Windows sharing violations.

    A serving reader holding *dst* open without ``FILE_SHARE_DELETE`` (CPython's
    default on Windows) makes ``os.replace`` raise ``PermissionError``; that
    handle is short-lived, so a brief retry wins. On POSIX the first attempt
    succeeds (rename over an open file is allowed), so the loop is inert. The
    pre-generation in-place swap carried this retry; it was dropped in the
    rewrite and is restored here.
    """
    for attempt in range(_POINTER_REPLACE_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _POINTER_REPLACE_RETRIES - 1:
                raise
            time.sleep(_POINTER_REPLACE_BACKOFF_S)


def _wal(p: Path) -> Path:
    return p.with_name(p.name + '-wal')


def _shm(p: Path) -> Path:
    return p.with_name(p.name + '-shm')
