"""One rollback representation for encrypted retrieval descriptors.

Each main file is a settled SQL snapshot with its own shared-payload root.
Sidecars are recorded as absent: their committed contents are in that snapshot.
Callers own the offline operation and its retained rollback directory.
"""
import shutil
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager, suppress
from pathlib import Path

from daecore import file_probe
from daecore.storage.index.connections import open_db_readonly, snapshot_index_copy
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
            if item['existed'] and item['format'] == 'metadata':
                lifetime.enter_context(protect_index_move(source / 'index' / item['name'], target / 'index' / item['name']))
        yield


def _check(item: dict) -> None:
    """Refuse a record that names no plain file or a kind of copy this version does not know."""
    name = item['name']
    plain = name not in {'', '..'} and '\\' not in name and Path(name).name == name
    if not plain or item.get('format') not in {'metadata', 'file'}:
        raise ValueError('invalid index snapshot member')


def snapshot_family(source: Path, directory: Path) -> list[dict]:
    """Copy one index into this folder and list its members: settled in one file, or byte for byte when unreadable."""
    source = Path(source)
    settled = _is_readable(source)
    if settled:
        # Once source admission succeeds, a copy/publication failure is
        # an actual failed snapshot, never a reason to change formats.
        snapshot_index_copy(source, directory / source.name)
    else:
        directory.mkdir(parents=True, exist_ok=True)
    items = []
    for suffix in ('', '-wal', '-shm'):
        member = source.with_name(source.name + suffix)
        existed = not suffix if settled else file_probe.path_is_file(member)
        if existed and not settled:
            shutil.copy2(member, directory / member.name)
        items.append({'name': member.name, 'target': str(member), 'existed': existed,
                      'format': 'metadata' if settled and not suffix else 'file'})
    return items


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
            snapshot_index_copy(source, work.payload, source_snapshot=True)
            held.enter_context(protect_index_move(work.payload, target))
        else:
            shutil.copy2(source, work.payload)
        yield work.payload
