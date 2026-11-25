"""Reuse of the compiled core across source updates.

A source update compiles ``daecore-core`` from ``core/``. While the files that
``core/pyproject.toml`` declares as its build inputs are unchanged, the wheel an
earlier update built and a selected runtime recorded is reused instead. The
cache lives under the Daecore home and the artifact janitor bounds it. This module also owns the two fingerprints an
update derives from build inputs: the source tree hash that names runtime
directories and the native identity that names cache entries.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe
from daecore._atomic_file import atomic_copy_file, atomic_write_bytes

# The record beside an installed runtime naming the native inputs its core was
# built from.
CORE_IDENTITY_SCHEMA_VERSION = 1

# Three entries cover the working revision, the one before it, and a branch
# an operator moves between; beyond that a stale wheel is only disk.
_KEEP = 3
# A writer's staging directory lives for one file copy; an hour-old one was
# left by a process that died before renaming it into place.
_STAGING_GRACE = 3600.0

_SKIP_DIRS = {'__pycache__'}
_SKIP_SUFFIXES = {'.pyc', '.pyo'}
_SKIP_NAMES = {'.DS_Store'}


def build_inputs(directory: Path, *, output: Path | None = None) -> list[Path]:
    """Every file under ``directory`` that is a build input.

    Build noise (``__pycache__``, bytecode, ``.DS_Store``), a nested ``.git``
    and the compiler's ``output`` tree are not inputs; none is traversed.
    """
    # A standalone source archive has no bundled core project. Confirmed
    # absence is valid here; an inaccessible input tree is never empty.
    if not file_probe.path_is_dir(directory):
        return []
    files: list[Path] = []
    for current, directories, names in file_probe.path_walk(directory):
        directories[:] = [
            name for name in directories
            if name not in _SKIP_DIRS and name != '.git' and Path(current) / name != output
        ]
        files.extend(
            Path(current) / name for name in names
            if Path(name).suffix not in _SKIP_SUFFIXES and name not in _SKIP_NAMES
        )
    return files


def digest_inputs(files: list[Path], *, root: Path, seed: bytes = b'') -> str:
    """SHA-256 over each file's ``root``-relative path and content, in path order."""
    digest = hashlib.sha256(seed)
    for path in sorted(files):
        digest.update(str(path.relative_to(root)).replace(os.sep, '/').encode('utf-8'))
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def source_tree_hash(install_spec: str) -> str | None:
    """Stable content hash of a LOCAL source tree, or None for a published spec.

    Fingerprints EVERY file the wheel ships from ``src/`` — not just ``*.py``.
    The Hatch wheel sets ``packages = ["src/daecore"]``, so it carries package
    data (setup templates, admission model data, ...) alongside the modules. Hashing only ``*.py`` would let a
    template- or asset-only fix share a fingerprint with the
    installed build, so the no-op fast path would wrongly skip shipping it. Build
    noise (``__pycache__``/``*.pyc``/``.DS_Store``) is excluded so the hash is
    deterministic. Native source and package metadata inputs are included; the
    native compiler's target directory is not. Each file's repo-relative path
    is hashed too, so a rename alone changes it.

    A published install carries no inspectable tree → None → never short-circuits.
    """
    if not file_probe.path_is_dir(install_spec):
        return None
    root = Path(install_spec)
    src = root / 'src'
    if not file_probe.path_is_dir(src):
        return None
    native = root / 'core'
    files = [*build_inputs(src), *build_inputs(native, output=native / 'target')]
    files.extend(
        root / name for name in ('pyproject.toml', 'README.md', 'LICENSE', 'NOTICE')
        if file_probe.path_is_file(root / name)
    )
    return digest_inputs(files, root=root)


@dataclass(frozen=True)
class CompiledCore:
    """The compiled core an update installs.

    ``built`` is the wheel compiled by this run when no published entry matched
    ``identity``. It is published for reuse only once a runtime recording this
    identity has been validated and selected, so the cache never serves a core
    that no update has run. Deleting ``core-wheels/<identity>`` under the
    Daecore home forces a rebuild.
    """

    identity: str
    built: Path | None
    binary_identity: str | None = None


def core_build_files(native: Path) -> list[Path]:
    """The files a compiled core is built from, as ``[tool.daecore-core] build-inputs`` names them.

    The build backend copies exactly these into its stage and builds only from
    that copy, so a file outside the declaration, such as a release note or a
    release check, never reaches a wheel. A folder entry, ending in ``/``,
    expands to every file beneath it as the backend expands it, so no staged
    file escapes the key. A tree that declares nothing or lacks a declared
    file cannot be built, and is refused before any compiling starts.
    """
    import tomllib

    project = native / 'pyproject.toml'
    try:
        declared = tomllib.loads(project.read_text(encoding='utf-8'))['tool']['daecore-core']['build-inputs']
    except (KeyError, TypeError, ValueError):
        declared = None
    if not isinstance(declared, list) or not all(isinstance(entry, str) and entry for entry in declared):
        raise RuntimeError(f'compiled source is incomplete: {project} declares no build inputs')
    files: list[Path] = []
    for entry in declared:
        path = native / entry
        if entry.endswith('/') and file_probe.path_is_dir(path):
            files.extend(child for child in file_probe.path_rglob(path, '*') if file_probe.path_is_file(child))
        elif not entry.endswith('/') and file_probe.path_is_file(path):
            files.append(path)
        else:
            raise RuntimeError(f'compiled source is incomplete: {path} is missing')
    return files


def native_core_identity(native: Path) -> str:
    """Content hash of the files the core is built from, with the tags its wheel carries.

    The interpreter tag and machine belong in the key because the wheel is
    specific to both. The host toolchain is not part of the key: a compiler or
    linker upgrade leaves a published wheel valid, and the next native source
    change rebuilds with the new one.
    """
    seed = f'{sys.implementation.cache_tag}\0{platform.machine()}\0'.encode()
    return digest_inputs(core_build_files(native), root=native, seed=seed)


def native_binary_identity(native: Path) -> str | None:
    """Qualify the one metadata-only change the backend supports: README text."""
    import tomllib

    try:
        project = tomllib.loads((native / 'pyproject.toml').read_text(encoding='utf-8'))
        if project['project']['readme'] != 'README.md' or not file_probe.path_is_file(native / 'README.md'):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    files = [path for path in core_build_files(native) if path != native / 'README.md']
    seed = f'{sys.implementation.cache_tag}\0{platform.machine()}\0'.encode()
    return digest_inputs(files, root=native, seed=seed)


def _cache_root() -> Path:
    from daecore.paths import home

    return home() / 'core-wheels'


def cached_core_wheel(identity: str) -> Path | None:
    """The one core wheel published for these native inputs, or None.

    A directory holding anything but exactly one ``daecore-core`` wheel is not
    a usable entry: publication is a directory rename, so a partial entry
    cannot appear under this name, and an ambiguous or foreign one is a reason
    to rebuild rather than guess.
    """
    from packaging.utils import parse_wheel_filename

    entry = _cache_root() / identity
    try:
        wheels = sorted(file_probe.path_glob(entry, '*.whl')) if file_probe.path_is_dir(entry) else []
    except OSError:
        return None
    if len(wheels) != 1:
        return None
    try:
        name = parse_wheel_filename(wheels[0].name)[0]
    except ValueError:
        return None
    return wheels[0] if name == 'daecore-core' else None


def store_core_wheel(identity: str, wheel: Path, *, binary_identity: str | None = None) -> str | None:
    """Publish one core wheel for reuse; the reason when it could not be.

    The entry is assembled under a private temporary name and renamed into
    place, so a reader either sees a complete entry or none and two writers
    never share a staging directory. A cache never fails an update: the caller
    reports the reason and carries on.
    """
    cache = _cache_root()
    entry = cache / identity
    staging: Path | None = None
    try:
        if file_probe.path_exists(entry):
            return None
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f'.{identity}.', dir=cache))
        if not atomic_copy_file(wheel, staging / wheel.name):
            return f'could not copy {wheel.name} into {cache}'
        if binary_identity is not None:
            from daecore.file_hash import sha256_file

            (staging / 'build-inputs.json').write_text(json.dumps({
                'schema': 1, 'binary_identity': binary_identity,
                'wheel_sha256': sha256_file(staging / wheel.name),
            }), encoding='utf-8')
        staging.replace(entry)
        staging = None
        _prune(cache, keep=_KEEP)
        return None
    except OSError as exc:
        return f'{cache}: {exc}'
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def refresh_core_readme(native: Path, binary_identity: str | None, destination: Path) -> Path | None:
    """Repackage a qualified core when only its README changed, or rebuild.

    No binary is taken from compiler staging. The source key and wheel digest
    were published together after runtime validation; legacy entries without
    that evidence cannot take this path. Signed or unfamiliar wheels rebuild.
    """
    if binary_identity is None:
        return None
    try:
        entries = sorted(_cache_root().iterdir(), key=lambda path: path.stat().st_mtime, reverse=True)
    except OSError:
        return None
    for entry in entries[:_KEEP]:
        try:
            manifest = json.loads((entry / 'build-inputs.json').read_text(encoding='utf-8'))
            if manifest.get('schema') != 1 or manifest.get('binary_identity') != binary_identity:
                continue
            wheel = cached_core_wheel(entry.name)
            if wheel is None:
                continue
            from daecore.core_wheel_metadata import replace_readme

            target = destination / wheel.name
            replace_readme(wheel, target, (native / 'README.md').read_text(encoding='utf-8'),
                           expected_sha256=manifest.get('wheel_sha256'))
            return target
        except (OSError, ValueError, TypeError, AttributeError):
            continue  # Unverifiable cache evidence means a normal source build.
    return None


def _prune(cache: Path, *, keep: int):
    """Keep the entries most recently published or reused; remove the rest.

    A staging directory older than the grace period was left by a writer that
    died before renaming it into place, and goes too. Returns what was removed
    or could not be, as work results.
    """
    from daecore.operation_files import WorkResult

    try:
        children = list(cache.iterdir())
    except OSError as exc:
        return (WorkResult(cache, 'failed', str(exc)),)
    entries: list[tuple[float, Path]] = []
    stale: list[tuple[Path, str]] = []
    now = time.time()
    for path in children:
        try:
            if not file_probe.path_is_dir(path):
                continue
            modified = path.stat().st_mtime
        except OSError:
            continue
        if not path.name.startswith('.'):
            entries.append((modified, path))
        elif now - modified > _STAGING_GRACE:
            stale.append((path, 'staging left by an interrupted publication'))
    entries.sort(reverse=True)
    stale.extend((path, 'superseded compiled core') for _modified, path in entries[keep:])
    results = []
    for path, reason in stale:
        size = _tree_bytes(path)
        try:
            shutil.rmtree(path)
        except OSError as exc:
            results.append(WorkResult(path, 'failed', str(exc)))
        else:
            results.append(WorkResult(path, 'removed', reason, bytes_removed=size))
    return tuple(results)


def _tree_bytes(path: Path) -> int:
    try:
        return sum(item.stat().st_size for item in file_probe.path_rglob(path, '*') if file_probe.path_is_file(item))
    except OSError:
        return 0


def collect_core_wheels(home: Path):
    """Bound the compiled-core cache under ``home`` for the artifact janitor."""
    cache = Path(home) / 'core-wheels'
    if not file_probe.path_is_dir(cache):
        return ()
    return _prune(cache, keep=_KEEP)


def record_core_identity(venv_dir: Path, identity: str) -> None:
    """Bind an installed runtime to the native inputs its core was built from.

    Written beside the runtime rather than into shared update state: the claim
    is about this artifact, and it stays true for as long as the artifact does.
    The installed payload digest covers the Daecore package only, so this file
    changes no fingerprint. The update publishes a built core only when this
    record names its identity, so a record that could not be written keeps the
    core out of the cache.
    """
    payload = {'schema': CORE_IDENTITY_SCHEMA_VERSION, 'core_identity': identity}
    atomic_write_bytes(
        venv_dir / 'core-identity.json',
        json.dumps(payload, indent=2).encode('utf-8') + b'\n',
    )


def installed_core_identity(runtime: Path) -> str | None:
    """The identity a runtime's install recorded, or None when it recorded none."""
    try:
        payload = json.loads((runtime / 'core-identity.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get('schema') != CORE_IDENTITY_SCHEMA_VERSION:
        return None
    identity = payload.get('core_identity')
    return identity if isinstance(identity, str) else None
