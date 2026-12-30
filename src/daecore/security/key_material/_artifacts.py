"""Which encrypted files a Daecore home holds, and which of them can prove a key."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from daecore import file_probe
from daecore.security.key_material._errors import KeyMaterialUnavailableError
from daecore.security.key_material._records import (
    HOME_ID_FILENAME,
    KEYSTORE_SUBDIR,
    PROVIDER_RECORD_FILENAME,
)

# The key family that seals a file. A project store carries its folder's name instead, and a folder's name can
# never hold a separator.
META, ERASURE, TRANSFER, INDEX = 'meta', '/erasure', '/transfer', '/index'


def home_root(home: Path | None) -> Path:
    if home is not None:
        return Path(home)
    from daecore.paths import home as system_home

    return system_home()


def encrypted_artifacts_present(home: Path | None = None) -> bool:
    """Whether this home already holds encrypted key or store files.

    An unreadable folder counts as yes: a new key over files that the scan missed would make them unreadable for good.
    """
    root = home_root(home)
    return _holds((root / KEYSTORE_SUBDIR, '*.sealed')) or _content_in(root)


def encrypted_artifacts_present_for_config(config, *, home: Path | None = None) -> bool:
    """Probe the installation home and the configured index for ciphertext."""
    return encrypted_artifacts_present(home) or _index_present(config)


def content_present(home: Path, config=None) -> bool:
    """Whether content ciphertext exists, excluding provider material itself."""
    return _content_in(home) or _index_present(config) or _catalog_present(config)


def _content_in(home: Path) -> bool:
    from daecore.paths import import_state_paths

    try:
        if import_state_paths(home):
            return True
    except OSError:
        return True
    return _holds((home, '*.enc'), (home / 'projects', '*/store.enc'), (home, '*.gen-*'))


def _holds(*places: tuple[Path, str]) -> bool:
    try:
        return any(next(file_probe.path_glob(folder, pattern), None) is not None for folder, pattern in places)
    except OSError:
        return True


def _index_present(config) -> bool:
    index_path = getattr(config, 'index_path', None)
    if index_path is None:
        return False
    from daecore.storage.index.pointer import pointer_path

    base = Path(index_path)
    try:
        return (
            file_probe.path_exists(base)
            or file_probe.path_exists(pointer_path(base))
            or any(file_probe.path_glob(base.parent, base.name + '.gen-*'))
        )
    except OSError:
        return True


def _catalog_present(config) -> bool:
    index_path = getattr(config, 'index_path', None)
    if index_path is None:
        return False
    from daecore.storage.index.pointer import catalog_paths

    try:
        return any(file_probe.path_is_file(path) for path in catalog_paths(Path(index_path)))
    except OSError:
        return True


def witnesses(home: Path, config=None) -> list[tuple[Path, str]]:
    """Files that a key can be proved against, each with the key family that seals it, the cheapest first.

    Index files count too: a home can hold an index and nothing else, and must still be able to prove its key.
    """
    found: dict[str, tuple[Path, str]] = {}
    for path, family in _sealed_files(home, config):
        with _inspecting(f'cannot inspect encrypted key witness {path}'):
            if file_probe.path_is_file(path) and path.stat().st_size > 0:
                found.setdefault(str(path.resolve(strict=False)), (path, family))
    return list(found.values())


@contextmanager
def _inspecting(problem: str):
    """An unreadable place could hide the file that disproves a key, so it is no answer."""
    try:
        yield
    except OSError as exc:
        raise KeyMaterialUnavailableError(f'{problem}: {exc}') from exc


def _sealed_files(home: Path, config) -> Iterator[tuple[Path, str]]:
    from daecore.paths import import_state_paths

    yield home / 'meta.enc', META
    yield home / 'erasure.enc', ERASURE
    with _inspecting(f'cannot enumerate encrypted stores under {home}'):
        stores = sorted(file_probe.path_glob(home / 'projects', '*/store.enc'))
    for store in stores:
        yield store, store.parent.name
    with _inspecting(f'cannot inspect transfer ciphertext under {home}'):
        jobs = import_state_paths(home)
    for job in jobs:
        yield job, TRANSFER
    with _inspecting('cannot inspect encrypted index files'):
        index_files = list(_index_files(home, config))
    for path in index_files:
        yield path, INDEX


def _index_files(home: Path, config) -> Iterator[Path]:
    from daecore.storage.index.pointer import catalog_paths

    own = home / 'index.db'
    yield from _generations(home, '*.gen-*')
    yield from catalog_paths(own)
    index_path = getattr(config, 'index_path', None)
    if index_path is None:
        return
    base = Path(index_path)
    # A broken pointer must not prevent proving the key for a cold rebuild.
    yield base
    if base != own:
        yield from _generations(base.parent, base.name + '.gen-*')
        yield from catalog_paths(base)


def _generations(folder: Path, pattern: str) -> Iterator[Path]:
    from daecore.storage.index.diagnostics import source_blocker
    from daecore.storage.index.pointer import logical_index_base

    for path in sorted(file_probe.path_glob(folder, pattern), reverse=True):
        base = logical_index_base(path)
        if base != path and source_blocker(base, path) is None:
            yield path


def owns_keystore_dir(path: Path) -> bool:
    """Whether ``path`` is a Daecore key folder, judged by the files in it.

    The name proves nothing: ``.keystore`` is also the default Java and Android keystore file.
    """
    try:
        return file_probe.path_is_dir(path) and (
            any(file_probe.path_glob(path, '*.sealed'))
            or file_probe.path_exists(path / HOME_ID_FILENAME)
            or file_probe.path_exists(path / PROVIDER_RECORD_FILENAME)
        )
    except OSError:
        return False
