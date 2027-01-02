"""Rollback copies of index files, and how each kind is put back.

``exact``: the settled file byte for byte. It uses its original's payload protection.
``metadata``: a copy made page by page because the file was in use, with payload protection of its own.
``file``: the bytes of an index that cannot be read, which never count as a verified copy.

The first two hold everything in the main file, so side files are recorded as absent. Callers own the offline
operation and its retained rollback directory.
"""
import shutil
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager, suppress
from pathlib import Path

from daecore import file_probe
from daecore.storage.index.connections import open_db_readonly
from daecore.storage.index.exact_copy import copy_exactly
from daecore.storage.index.index_copy import (
    export_index,
    protect_exact_copy,
    require_intact_pages,
    save_exact_copy,
)
from daecore.storage.index.publication_undo import ProjectionUndo as ProjectionUndo


@contextmanager
def protect_snapshot_move(source: Path, target: Path, *, items: list[dict]):
    """Protect rollback descriptors before sealing their containing folder.

    Sibling folders preserve the descriptors' relative catalog locations.
    Catalog ownership must name the final metadata files before the rename can
    land. Opaque file copies keep their exact bytes and original bindings; the
    caller's offline fence retains the original payloads until recovery ends.
    """
    from daecore.storage.index.shared_generations import protect_index_move

    if source.parent.resolve() != target.parent.resolve():
        raise ValueError('snapshot sealing requires sibling directories')
    with ExitStack() as lifetime:
        for item in items:
            _check(item)
            copy, place = source / 'index' / item['name'], target / 'index' / item['name']
            if item['existed'] and item['format'] == 'metadata':
                lifetime.enter_context(protect_index_move(copy, place))
            elif item['existed'] and item['format'] == 'exact':
                lifetime.enter_context(protect_exact_copy(copy, Path(item['target']), place))
        yield


def _check(item: dict) -> None:
    """Refuse a record that names no plain file or a kind of copy this version does not know."""
    name = item['name']
    plain = name not in {'', '..'} and '\\' not in name and Path(name).name == name
    if not plain or item.get('format') not in {'exact', 'metadata', 'file'}:
        raise ValueError('invalid index snapshot member')


def snapshot_family(source: Path, directory: Path) -> list[dict]:
    """Copy one index into this folder and list its members, each with the kind of its copy."""
    source = Path(source)
    if not _is_readable(source):
        return [_save_bytes(source.with_name(source.name + suffix), directory) for suffix in ('', '-wal', '-shm')]
    # Once source admission succeeds, a copy/publication failure is
    # an actual failed snapshot, never a reason to change formats.
    kind = 'exact' if save_exact_copy(source, directory / source.name) else 'metadata'
    if kind == 'metadata':
        export_index(source, directory / source.name)
    return [_member(source, existed=True, kind=kind),
            *(_member(source.with_name(source.name + suffix), existed=False, kind='file') for suffix in ('-wal', '-shm'))]


def _member(path: Path, *, existed: bool, kind: str) -> dict:
    return {'name': path.name, 'target': str(path), 'existed': existed, 'format': kind}


def _save_bytes(path: Path, directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    existed = file_probe.path_is_file(path)
    if existed:
        shutil.copy2(path, directory / path.name)
    return _member(path, existed=existed, kind='file')


def _is_readable(source: Path) -> bool:
    """Whether the index opens with its shared payloads.

    Canonical restore must also recover from an unreadable derived index. Its
    opaque bytes are preserved, never called a verified shared snapshot. The
    caller's durable offline fence excludes reclamation until this rollback is
    finished or released.
    """
    from daecore.storage.database import EncryptedDbUnavailable
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.key import IndexKeyUnavailable, PlaintextIndexAfterEncryptionError
    from daecore.storage.index.payloads import require_current_references

    if not file_probe.path_is_file(source):
        return False
    try:
        with closing(open_db_readonly(source, allow_wal=True)) as conn:
            require_current_references(conn)
    except (EncryptedDbUnavailable, IndexKeyUnavailable, PlaintextIndexAfterEncryptionError, SchemaMismatchError):
        return False
    return True


def restore_families(items: list[dict], directory: Path) -> None:
    """Put every index file back as the snapshot in this folder has it."""
    from daecore.file_replace import LONG_WAIT_S, durable_replace, remove_file

    for item in items:
        _check(item)
        if item['existed'] and not file_probe.path_is_file(directory / item['name']):
            raise FileNotFoundError(directory / item['name'])
    # Complete every fallible read, key lookup and export before touching the
    # live family. Replacement files stay on their destination volume and have
    # independent protection until each atomic rename finishes.
    with ExitStack() as prepared:
        staged = {item['target']: prepared.enter_context(_staged(item, directory)) for item in items if item['existed']}
        # The containing offline fence excludes all readers.
        for item in _by_family(items):
            if item['existed']:
                durable_replace(staged[item['target']], Path(item['target']))
            else:
                with suppress(FileNotFoundError):
                    remove_file(Path(item['target']), timeout=LONG_WAIT_S)


def _by_family(items: list[dict]) -> Iterator[dict]:
    """Each index file after its own side files, so that a fault never pre-deletes unrelated generations."""
    members = {item['target']: item for item in items}
    for main in members:
        if not main.endswith(('-wal', '-shm')):
            yield from (members[main + suffix] for suffix in ('-wal', '-shm', '') if main + suffix in members)


@contextmanager
def _staged(item: dict, directory: Path):
    """A copy of one snapshot member on its destination's volume, protected until it has replaced the old file."""
    from daecore.operation_files.work_area import WorkArea
    from daecore.paths import home
    from daecore.storage.index.shared_generations import protect_index_move

    source, target = directory / item['name'], Path(item['target'])
    target.parent.mkdir(parents=True, exist_ok=True)
    area = WorkArea.for_publication(home(), target)
    with area.allocate('index-rollback', reason='verified retrieval rollback replacement') as work, ExitStack() as held:
        if item['format'] == 'metadata':
            export_index(source, work.payload, frozen=True)
            held.enter_context(protect_index_move(work.payload, target))
        elif item['format'] == 'exact':
            held.enter_context(protect_exact_copy(source, target, target))
            copy_exactly(source, work.payload)
            require_intact_pages(work.payload)
        else:
            shutil.copy2(source, work.payload)
        yield work.payload
