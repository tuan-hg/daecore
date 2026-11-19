"""One rollback representation for encrypted retrieval descriptors.

Each main file is a settled SQL snapshot with its own shared-payload root.
Sidecars are recorded as absent: their committed contents are in that snapshot.
Callers own the offline operation and its retained rollback directory.
"""
import shutil
from contextlib import ExitStack, closing, contextmanager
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
            name = item['name']
            if (not name or name in {'.', '..'} or '/' in name or '\\' in name
                    or Path(name).name != name or item['format'] not in {'metadata', 'file'}):
                raise ValueError('invalid index snapshot member')
            if item['existed'] and item['format'] == 'metadata':
                lifetime.enter_context(protect_index_move(source / 'index' / name, target / 'index' / name))
        yield


def snapshot_family(source: Path, directory: Path) -> list[dict]:
    from daecore.storage.database import EncryptedDbUnavailable
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.key import IndexKeyUnavailable, PlaintextIndexAfterEncryptionError
    from daecore.storage.index.payloads import require_current_references

    source = Path(source)
    present = file_probe.path_is_file(source)
    metadata = present
    if present:
        try:
            with closing(open_db_readonly(source, allow_wal=True)) as conn:
                require_current_references(conn)
        except (EncryptedDbUnavailable, IndexKeyUnavailable, PlaintextIndexAfterEncryptionError, SchemaMismatchError):
            # Canonical restore must also recover from an unreadable derived
            # index. Preserve those opaque bytes; do not pretend they are a
            # verified shared snapshot. The caller's durable offline fence
            # excludes reclamation until this rollback is finished or released.
            metadata = False
        if metadata:
            # Once source admission succeeds, a copy/publication failure is
            # an actual failed snapshot, never a reason to change formats.
            snapshot_index_copy(source, directory / source.name)
    if not metadata:
        directory.mkdir(parents=True, exist_ok=True)
        for suffix in ('', '-wal', '-shm'):
            member = Path(str(source) + suffix)
            if file_probe.path_is_file(member):
                shutil.copy2(member, directory / member.name)
    return [
        {'name': source.name + suffix, 'target': str(source) + suffix,
         'existed': present and not suffix if metadata else file_probe.path_is_file(Path(str(source) + suffix)),
         'format': 'metadata' if metadata and not suffix else 'file'}
        for suffix in ('', '-wal', '-shm')
    ]


def restore_families(items: list[dict], directory: Path) -> None:
    from daecore.operation_files import WorkArea
    from daecore.paths import home
    from daecore.storage.index.generations import _replace_with_retry
    from daecore.storage.index.shared_generations import protect_index_move

    for item in items:
        if item.get('format') not in {'metadata', 'file'}:
            raise ValueError('unknown retrieval rollback snapshot format')
        if item['existed'] and not file_probe.path_is_file(directory / item['name']):
            raise FileNotFoundError(directory / item['name'])
    # Complete every fallible read, key lookup and export before touching the
    # live family. Replacement files stay on their destination volume and have
    # independent protection until each atomic rename finishes.
    with ExitStack() as prepared:
        replacements = {}
        for item in items:
            if not item['existed']:
                continue
            source, target = directory / item['name'], Path(item['target'])
            target.parent.mkdir(parents=True, exist_ok=True)
            area = WorkArea.for_publication(home(), target)
            work = prepared.enter_context(area.allocate('index-rollback', reason='verified retrieval rollback replacement'))
            staged = work.payload
            if item['format'] == 'metadata':
                snapshot_index_copy(source, staged, source_snapshot=True)
                prepared.enter_context(protect_index_move(staged, target))
            else:
                shutil.copy2(source, staged)
            replacements[item['target']] = staged

        # The containing offline fence excludes all readers. Sidecar work is
        # completed per family; a fault never pre-deletes unrelated generations.
        for main in (item for item in items if not item['name'].endswith(('-wal', '-shm'))):
            family = [row for row in items if row['target'] in
                      {main['target'], main['target'] + '-wal', main['target'] + '-shm'}]
            for item in sorted(family, key=lambda row: not row['name'].endswith(('-wal', '-shm'))):
                target = Path(item['target'])
                if item['existed']:
                    _replace_with_retry(replacements[item['target']], target)
                else:
                    target.unlink(missing_ok=True)
