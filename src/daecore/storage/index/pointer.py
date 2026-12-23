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
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe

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
    """Generation activation forbids fallback but the pointer is unusable."""


class GenerationSchemaError(RuntimeError):
    """A generation control file uses a schema this runtime cannot interpret."""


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


def _generation_activation_enabled(base: str | Path, *, read_metadata=None) -> bool:
    marker = generation_activation_marker(base)
    try:
        payload = json.loads(marker.read_text(encoding='utf-8') if read_metadata is None else read_metadata(marker))
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as exc:
        raise GenerationSchemaError(
            f'generation activation marker at {marker} is unreadable or malformed'
        ) from exc
    if (
        not isinstance(payload, dict)
        or type(payload.get('schema')) is not int
        or payload['schema'] != _ACTIVATION_MARKER_SCHEMA
    ):
        raise GenerationSchemaError(
            f'generation activation marker at {marker} uses an unsupported schema'
        )
    return True


def _invalid_pointer(
    base: str | Path,
    detail: str,
    *,
    activated: bool,
) -> None:
    if activated:
        marker = generation_activation_marker(base)
        raise GenerationActivationError(
            f'generations are activated at {marker}, but the generation '
            f'pointer is {detail}; refusing {Path(base)} base-file fallback.'
        )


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


def read_pointer(base: str | Path, *, read_metadata=None) -> Pointer | None:
    """Return the installed generation or the not-yet-activated ``None`` state.

    Once the activation marker exists, an unset, invalid, or dangling pointer
    raises :class:`GenerationActivationError`; base-file fallback is then
    permanently forbidden.
    """
    activated = _generation_activation_enabled(base, read_metadata=read_metadata)
    pp = pointer_path(base)
    try:
        raw = json.loads(pp.read_text(encoding='utf-8') if read_metadata is None else read_metadata(pp))
    except FileNotFoundError:
        _invalid_pointer(base, 'missing', activated=activated)
        return None
    except (OSError, ValueError):
        _invalid_pointer(base, 'unreadable or malformed', activated=activated)
        return None
    if not isinstance(raw, dict):
        _invalid_pointer(base, 'malformed', activated=activated)
        return None
    if 'schema' not in raw:
        _invalid_pointer(base, 'malformed', activated=activated)
        return None
    if type(raw['schema']) is not int or raw['schema'] != _POINTER_SCHEMA:
        raise GenerationSchemaError(
            f'generation pointer at {pp} uses an unsupported schema'
        )
    try:
        generation = int(raw['generation'])
        name = str(raw['filename'])
    except (KeyError, TypeError, ValueError):
        _invalid_pointer(base, 'malformed', activated=activated)
        return None
    gen_file = Path(base).with_name(name)
    if not file_probe.path_exists(gen_file):
        _invalid_pointer(
            base,
            f'dangling (missing {gen_file.name})',
            activated=activated,
        )
        return None
    return Pointer(
        generation=generation,
        path=gen_file,
        created_at=float(raw.get('created_at', 0.0)),
    )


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
