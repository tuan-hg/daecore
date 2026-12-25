"""Where a logical index is served from: the generation pointer and its file names.

Readers resolve the pointer beside a logical base (``index.db.pointer.json``) to the
generation file it names (``index.db.gen-0007``). Before the first generation is
committed, a missing pointer resolves to the bare base path. The first committed
generation publishes an irreversible activation marker; after that, a missing,
malformed, or dangling pointer fails closed instead of reopening the base file.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe
from daecore._durable_file import read_while_replaced

POINTER_SUFFIX = '.pointer.json'
ACTIVATION_SUFFIX = '.generations-activated.json'
_GEN_FMT = '.gen-{n:04d}'
_POINTER_SCHEMA = 1
_ACTIVATION_MARKER_SCHEMA = 1


def index_file_family(base: Path) -> tuple[Path, re.Pattern[str]]:
    """Recognized files beside an index, for bounded resource accounting."""
    suffix = (r'(?:-wal|-shm|\.gen-\d+(?:\.quarantined-[0-9a-f]+)?(?:-wal|-shm)?'
              r'|\.objects-[0-9a-f]{32}\.enc(?:-wal|-shm|\.roots)?'
              r'|\.generation\.lock|\.diagnostics'
              '|' + re.escape(POINTER_SUFFIX) + '|' + re.escape(ACTIVATION_SUFFIX) + ')?')
    return base, re.compile(re.escape(base.name) + suffix, re.IGNORECASE if os.name == 'nt' else 0)


def catalog_paths(base: Path):
    """Discover the payload catalogs allocated beside one logical index."""
    base = logical_index_base(Path(base))
    pattern = re.compile(re.escape(base.name) + r'\.objects-[0-9a-f]{32}\.enc')
    found = set(file_probe.path_glob(base.parent, base.name + '.objects-*.enc'))
    found.update(path.with_name(path.name[:-6]) for path in file_probe.path_glob(base.parent, base.name + '.objects-*.enc.roots'))
    for path in sorted(found):
        if pattern.fullmatch(path.name) and not file_probe.path_is_symlink(path):
            yield path


class GenerationActivationError(RuntimeError):
    """Generation activation forbids fallback but the pointer is missing, malformed or leads nowhere.

    ``named`` is the generation that the pointer names although its file is gone, or 0.
    """

    def __init__(self, message: str, *, named: int = 0) -> None:
        super().__init__(message)
        self.named = named


class GenerationSchemaError(RuntimeError):
    """A generation control file uses a schema this runtime cannot interpret."""


class GenerationSnapshotChangedError(RuntimeError):
    """The active generation did not stay stable long enough to capture."""


@dataclass(frozen=True)
class Pointer:
    generation: int
    path: Path          # absolute path of the generation file
    created_at: float


def pointer_path(base: str | Path) -> Path:
    base = Path(base)
    return base.with_name(base.name + POINTER_SUFFIX)


def generation_activation_marker(base: str | Path) -> Path:
    base = Path(base)
    return base.with_name(base.name + ACTIVATION_SUFFIX)


def encode_pointer(selected: Pointer) -> bytes:
    """The pointer file that selects this generation."""
    return json.dumps({
        'schema': _POINTER_SCHEMA,
        'generation': selected.generation,
        'filename': selected.path.name,
        'created_at': selected.created_at,
    }).encode('utf-8')


def encode_activation(activated_at: float) -> bytes:
    """The marker that forbids the base file from now on."""
    return json.dumps({'schema': _ACTIVATION_MARKER_SCHEMA, 'activated_at': activated_at}, sort_keys=True).encode('utf-8')


def _read_text(path: Path) -> str:
    return read_while_replaced(path).decode('utf-8')


def is_activated(base: str | Path, *, read_metadata: Callable[[Path], str] = _read_text) -> bool:
    """Whether a generation was ever published here, so that nothing may open the base file any more."""
    marker = generation_activation_marker(base)
    try:
        payload = json.loads(read_metadata(marker))
    except FileNotFoundError:
        return False
    except ValueError as exc:
        raise GenerationSchemaError(f'generation activation marker at {marker} is malformed') from exc
    if not isinstance(payload, dict) or not _is_schema(payload.get('schema'), _ACTIVATION_MARKER_SCHEMA):
        raise GenerationSchemaError(
            f'generation activation marker at {marker} uses an unsupported schema'
        )
    return True


def _is_schema(value: object, known: int) -> bool:
    return type(value) is int and value == known


def generation_path(base: str | Path, generation: int) -> Path:
    base = Path(base)
    return base.with_name(base.name + _GEN_FMT.format(n=generation))


def logical_index_base(path: str | Path) -> Path:
    """Return ``index.db`` for an exact ``index.db.gen-NNNN`` path.

    Builders and already-resolved readers legitimately open generation files
    directly. Encryption policy still belongs to the logical base, where the
    irreversible marker lives; treating the generation filename as a separate
    logical index could create plaintext after cutover.
    """
    path = Path(path)
    head, separator, tail = path.name.rpartition('.gen-')
    if separator and head and tail.isdigit():
        return path.with_name(head)
    return path


def read_pointer(base: str | Path, *, read_metadata: Callable[[Path], str] = _read_text) -> Pointer | None:
    """Return the installed generation or the not-yet-activated ``None`` state.

    Once the activation marker exists, an unset, invalid, or dangling pointer
    raises :class:`GenerationActivationError`; base-file fallback is then
    permanently forbidden. A control file that cannot be read raises its own
    ``OSError``: that proves nothing about the index, and whoever takes the
    pointer for lost deletes index files.
    """
    base = Path(base)
    activated = is_activated(base, read_metadata=read_metadata)
    try:
        return _selected(base, read_metadata)
    except GenerationActivationError:
        if activated:
            raise
        return None


def _selected(base: Path, read_metadata: Callable[[Path], str]) -> Pointer:
    try:
        record = json.loads(read_metadata(pointer_path(base)))
        if not _is_schema(record['schema'], _POINTER_SCHEMA):
            raise GenerationSchemaError(f'generation pointer at {pointer_path(base)} uses an unsupported schema')
        number = int(record['generation'])
        selected = Pointer(generation=number, path=generation_path(base, number),
                           created_at=float(record.get('created_at', 0.0)))
        if record['filename'] != selected.path.name:
            raise ValueError('the pointer names the file of another generation')
    except FileNotFoundError as exc:
        raise _unusable(base, 'missing') from exc
    except (LookupError, OverflowError, TypeError, ValueError) as exc:
        raise _unusable(base, 'malformed') from exc
    if not file_probe.path_exists(selected.path):
        raise _unusable(base, f'dangling (missing {selected.path.name})', named=selected.generation)
    return selected


def _unusable(base: Path, problem: str, *, named: int = 0) -> GenerationActivationError:
    return GenerationActivationError(
        f'generations are activated at {generation_activation_marker(base)}, but the generation '
        f'pointer is {problem}; refusing {base} base-file fallback.', named=named)


def unselect_generation(base: str | Path) -> None:
    """Serve no generation until a build publishes one. The activation marker stays, so reads refuse meanwhile
    instead of opening the base file. The caller holds the generation lease."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
    pointer_path(base).unlink(missing_ok=True)


def resolve_index_path(base: str | Path) -> Path:
    """The file to OPEN for the index logically located at ``base``.

    Pointer present and valid → its generation file; otherwise the base path
    itself (an isolated direct database, or nothing built yet).
    """
    ptr = read_pointer(base)
    return ptr.path if ptr is not None else Path(base)


@dataclass(frozen=True)
class GenerationSnapshot:
    """One stable logical-base to serving-generation binding."""

    base: Path
    path: Path
    generation: int | None
    token: tuple[int, float, int]
    pointer_created_at: float | None


def index_exists(base: str | Path) -> bool:
    """Whether a readable index exists at ``base``."""
    return file_probe.path_exists(resolve_index_path(base))


def observed_index_base() -> Path:
    """The index base that status and health read without a configuration."""
    from daecore.paths import home

    return home() / 'index.db'


def served_generation_state(base: str | Path) -> tuple[int | None, float | None]:
    """Tolerantly read the served generation number and pointer flip time."""
    try:
        pointer = read_pointer(base)
    except Exception:  # noqa: BLE001 - observability must remain available
        return (None, None)
    if pointer is None:
        return (None, None)
    return (pointer.generation, pointer.created_at)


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


def capture_generation_snapshot(
    base: str | Path,
    *,
    max_attempts: int = 3,
) -> GenerationSnapshot:
    """Capture a stable pointer binding under bounded concurrent flips."""
    if max_attempts < 1:
        raise ValueError('max_attempts must be at least 1')
    base_path = Path(base)
    for _attempt in range(max_attempts):
        before = generation_token(base_path)
        pointer = read_pointer(base_path)
        after = generation_token(base_path)
        expected_generation = pointer.generation if pointer is not None else -1
        if before != after or after[0] != expected_generation:
            continue
        return GenerationSnapshot(
            base=base_path,
            path=pointer.path if pointer is not None else base_path,
            generation=pointer.generation if pointer is not None else None,
            token=after,
            pointer_created_at=pointer.created_at if pointer is not None else None,
        )
    raise GenerationSnapshotChangedError(
        f'active index changed repeatedly while capturing {base_path}'
    )
