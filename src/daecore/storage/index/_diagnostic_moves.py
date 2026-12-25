"""Move owned failed-index families and retain their compact failure evidence."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore.operation_files.results import WorkError
from daecore.private_files import control_directory

from ._diagnostic_records import (
    _SUFFIXES,
    Diagnostic,
    file_identity,
    read_ownership,
    record_directory,
    save,
)


def phase_name(record: Diagnostic, *, closed: bool = False) -> Path:
    suffix = '.closed.json' if closed else '.json'
    return record_directory(record.base) / f"{record.value['source']}-{record.value['id']}{suffix}"


def publish_phase(record: Diagnostic, *, closed: bool = False) -> Diagnostic:
    from daecore.file_replace import durable_replace

    target = phase_name(record, closed=closed)
    if record.path == target:
        return record
    with control_directory(target.parent, trusted=True):
        try:
            target.lstat()
        except FileNotFoundError:
            pass
        else:
            raise WorkError('diagnostic phase destination is already occupied')
        durable_replace(record.path, target)
    return read_ownership(record.base, target)


def resume_record(record: Diagnostic) -> Diagnostic:
    with control_directory(record.base.parent, trusted=True):
        return publish_phase(move_members(record) if record.value['state'] == 'moving' else record)


def move_members(record: Diagnostic) -> Diagnostic:
    from contextlib import ExitStack

    from daecore.file_replace import durable_replace
    from daecore.storage.index.key import resolve_index_key
    from daecore.storage.index.pointer import catalog_paths
    from daecore.storage.index.shared_objects import SharedObjects

    source = record.base.parent / record.value['source']
    remaining = _pending_member_moves(record, source)
    if remaining:
        original = next(tuple(item['identity']) for item in record.value['members'] if item['suffix'] == '')
        if file_identity(source) != original:
            raise WorkError('the quarantine source name now belongs to another file')
        with ExitStack() as protected:
            key = None
            for catalog_path in catalog_paths(source):
                if key is None:
                    key = resolve_index_key(index_path=source)
                catalog = protected.enter_context(SharedObjects(catalog_path, key))
                for root_id in catalog.roots_protecting(source):
                    root = protected.enter_context(catalog.root(root_id, exclusive=True))
                    root.protect_file(record.primary)
            for origin, destination, expected in remaining:
                if file_identity(origin) != expected or file_identity(destination) is not None:
                    raise WorkError('diagnostic family changed before its move')
                durable_replace(origin, destination)
                from daecore.testing.crashpoints import crashpoint

                crashpoint('index-diagnostic-member-moved')
    return save(record.base, record.path, {**record.value, 'state': 'retained'}, previous=record)


def _pending_member_moves(record: Diagnostic, source: Path):
    remaining = []
    for suffix in _SUFFIXES:
        item = next((item for item in record.value['members'] if item['suffix'] == suffix), None)
        if item is None:
            continue
        origin, destination = Path(str(source) + suffix), Path(str(record.primary) + suffix)
        expected = tuple(item['identity'])
        present = file_identity(destination)
        if present is not None:
            if present != expected:
                raise WorkError('quarantined index member changed; its bytes are preserved')
            continue
        if file_identity(origin) != expected:
            raise WorkError('quarantine source was replaced or disappeared; the pending evidence is preserved')
        remaining.append((origin, destination, expected))
    return remaining


def pending_path(base: Path, source: Path) -> Path:
    return record_directory(base) / (source.name + '.pending.json')


def resume_source(base: Path, source: Path) -> tuple[Path, ...]:
    """Finish ownership of this candidate before a builder probes or reuses it."""
    try:
        record = read_ownership(base, pending_path(base, source))
    except FileNotFoundError:
        return ()
    complete = resume_record(record)
    return tuple(path for path, _identity in complete.members)


def source_blocker(base: Path, source: Path) -> str | None:
    """Pending move ownership survives pointer changes and ordinary pruning."""
    try:
        read_ownership(base, pending_path(base, source))
    except FileNotFoundError:
        return None
    except (OSError, WorkError) as exc:
        return f'Diagnostic source ownership cannot be verified: {exc}'
    return 'An unfinished diagnostic move still owns this generation family.'


def _empty_wal_index(path: Path, size: int) -> bool:
    """Recognize SQLite's initialized shared-memory index for an empty log without opening the database."""
    from daecore.file_read import read_bounded_regular

    if size != 32768:
        return False
    data = read_bounded_regular(path, max_bytes=32768)
    # sqlite.org/walformat.html: duplicated 48-byte headers, no committed frames or page mappings.
    return (len(data) == 32768 and data[:48] == data[48:96]
            and int.from_bytes(data[:4], sys.byteorder) == 3007000 and data[12] == 1
            and data[16:20] == bytes(4) and not any(data[136:]))


def owned_members(record: Diagnostic):
    present = []
    expected_members = dict(record.members)
    current = {Path(str(record.primary) + suffix): file_identity(Path(str(record.primary) + suffix))
               for suffix in _SUFFIXES}
    primary_matches = current[record.primary] == expected_members[record.primary]
    wal = Path(str(record.primary) + '-wal')
    original_wal = expected_members.get(wal)
    current_wal = current[wal]
    empty_log = (original_wal is None or original_wal[2] == 0) and (current_wal is None or current_wal[2] == 0)
    has_bookkeeping = False
    for path, identity in current.items():
        expected = expected_members.get(path)
        if identity is None:
            continue
        if identity != expected:
            bookkeeping = primary_matches and empty_log and (
                path == wal or path == Path(str(record.primary) + '-shm') and _empty_wal_index(path, identity[2]))
            if not bookkeeping:
                raise WorkError(f'diagnostic member changed; preserve the whole family for review: {path}')
            has_bookkeeping = True
        present.append((path, identity[2]))
    if has_bookkeeping and any(file_identity(path) != observed for path, observed in current.items()):
        raise WorkError('diagnostic family changed during inspection; preserve it for review')
    return tuple(present)
