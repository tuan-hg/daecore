"""The record of one home move, kept outside both homes, and the changes its owners make to the copy."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
from dataclasses import asdict
from pathlib import Path

from daecore import file_probe
from daecore._atomic_file import publication_area
from daecore.daemon.relocation import _backup as backup
from daecore.daemon.relocation.state import (
    RELOCATION_CONTROL_PATHS,
    RELOCATION_METADATA_MAX_BYTES,
    RELOCATION_RECEIPT_NAME,
    RelocationStateError,
    normalize_relocation_path,
    read_relocation_marker,
    relocation_marker_bytes,
    relocation_paths_equal,
    seal_relocation_marker,
)
from daecore.file_replace import replace_file, sync_parent
from daecore.lifecycle_gate import lifecycle_state_dir
from daecore.lock_wait import entered_when_free
from daecore.operation_files.work_area import WorkArea
from daecore.operations.tree_snapshot import (
    TreeSnapshotEntry,
    tree_snapshot_entries,
    tree_snapshot_sha256,
)
from daecore.private_files import control_directory, open_private, read_control_bytes
from daecore.relay_support.protocol import canonical_json_bytes, is_lower_hex
from daecore.relay_support.startup_files import SET_ASIDE_MARKER_NAME
from daecore.time_utils import format_time, utc_now
from daecore.tree_copy import CopiedPathChange


def relocation_work_home() -> Path:
    """Keep operation evidence outside every home that it may activate."""
    return lifecycle_state_dir() / 'relocations'


def relocation_record_path(journal_id: str) -> Path:
    if not is_lower_hex(journal_id, 32):
        raise RelocationStateError('relocation journal identity is invalid')
    return WorkArea(relocation_work_home()).root / f'relocation-{journal_id}'


def protected_exclusions(root: Path, *, model_home_relative: str | None) -> frozenset[str]:
    """Process locks and mutable diagnostics are not rollback data authority."""
    from daecore.daemon.runtime import runtime_copy_exclusions

    diagnostics = backup.mutable_paths(model_home_relative)
    for name in diagnostics:
        try:
            info = (root / name).lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise RelocationStateError(f'mutable process diagnostics are not a regular file: {root / name}')
    return frozenset(RELOCATION_CONTROL_PATHS | runtime_copy_exclusions(root) | diagnostics)


def protected_payload_sha256(root: Path, *, model_home_relative: str | None) -> str:
    return tree_snapshot_sha256(root, label='relocation preimage', error=RelocationStateError,
                                excluded_relative_paths=protected_exclusions(root, model_home_relative=model_home_relative), allow_empty=True)


def _publish(root: Path, path: Path, *, contents: bytes | None = None, link: str | None = None) -> None:
    # Keep disposable publication work outside either home. Its existing
    # external owner remains reachable even if recovery preserves staging.
    area = publication_area(root.parent / '.daecore-relocation-metadata')
    with area.allocate('relocation-metadata', reason='relocation metadata publication finished') as group:
        if link is not None:
            os.symlink(link, group.payload, target_is_directory=True)
        else:
            with os.fdopen(open_private(group.payload), 'wb') as stream:
                stream.write(contents)
                stream.flush()
                os.fsync(stream.fileno())
        replace_file(group.payload, path)
        sync_parent(path)


AWAITING_COMPLETION = 'Relocation is awaiting verified completion.'
# The service cleans up as it starts and holds a move's record for moments then. A report to a person waits it out.
RECORD_WAIT_SEC = 5.0
# What the record may still grow by after the copy: the target's identity and what removal notes.
_RECORD_GROWTH_RESERVE = 64 * 1024


def _save_source_backup(source: Path, record: dict, *, create: bool = False, reserve: int = 0) -> dict:
    sealed = backup.seal_record(record)
    raw = canonical_json_bytes(sealed) + b'\n'
    if len(raw) > RELOCATION_METADATA_MAX_BYTES - reserve:
        raise RelocationStateError("the move's record exceeds its size limit")
    area = WorkArea(relocation_work_home())
    path = relocation_record_path(record['journal_id'])
    if not create:
        context = area.open(path, timeout=0)
    else:
        context = area.allocate('relocation', work_id=record['journal_id'], state='retained',
                                reason=AWAITING_COMPLETION, reference=str(source))
    with context as group:
        if group.reference != str(source):
            raise RelocationStateError('relocation evidence belongs to another source')
        _publish(area.home, group.payload, contents=raw)
    if read_source_backup(source, journal_id=record['journal_id'], check_marker=False) != sealed:
        raise RelocationStateError('relocation backup did not read back')
    return sealed


def _moved_marker(source: Path, journal_id: str | None):
    """The marker of an old copy a move left; ``None`` when ``source`` has none, or it is no such copy."""
    if not file_probe.path_exists(source / SET_ASIDE_MARKER_NAME, follow_symlinks=False):
        return None
    with control_directory(source, trusted=True):
        marker = read_relocation_marker(source)
    if marker.state == 'decaying':
        return marker
    # A copy that never became a home carries the same file; it is not a moved source.
    if journal_id is not None:
        raise ValueError('source has another relocation marker')
    return None


def _stored_record(source: Path, journal_id: str, *, read_metadata, wait: float) -> bytes | None:
    area = WorkArea(relocation_work_home())
    path = relocation_record_path(journal_id)
    if not file_probe.path_exists(path, follow_symlinks=False):
        return None
    with entered_when_free(lambda: area.open(path, timeout=0), seconds=wait) as group:
        if group.reference is None or not relocation_paths_equal(group.reference, source):
            raise ValueError('relocation work reference names another source')
        return (read_metadata or read_control_bytes)(group.payload, max_bytes=RELOCATION_METADATA_MAX_BYTES)


def read_source_backup(source: Path, *, journal_id: str | None = None, check_marker: bool = True,
                       read_metadata=None, wait: float = 0.0) -> dict | None:
    """The record of the move that left ``source``, found by ``journal_id`` or through the old copy's marker.

    ``wait`` is how many seconds to wait while cleanup holds the record.
    """
    source = normalize_relocation_path(source)
    try:
        marker = _moved_marker(source, journal_id) if check_marker else None
        if marker is not None and journal_id is None:
            journal_id = marker.journal_id
        if journal_id is None:
            return None
        raw = _stored_record(source, journal_id, read_metadata=read_metadata, wait=wait)
        if raw is not None:
            return backup.validate_record(json.loads(raw), source, journal_id, marker)
        if marker is not None:
            raise ValueError('the old copy\'s marker has no owned relocation record')
        return None
    except (OSError, ValueError, TypeError, KeyError, RecursionError, RuntimeError) as exc:
        raise RelocationStateError(f'relocation source backup is unreadable or unsupported: {exc}') from exc


def read_relocation_record(journal_id: str, *, read_metadata=None, wait: float = 0.0) -> dict | None:
    """Read completed evidence independently of later source-path occupants; ``wait`` as in read_source_backup."""
    area = WorkArea(relocation_work_home())
    path = relocation_record_path(journal_id)
    if not file_probe.path_exists(path, follow_symlinks=False):
        return None
    with entered_when_free(lambda: area.open(path, timeout=0), seconds=wait) as group:
        source = Path(group.reference)
    return read_source_backup(source, journal_id=journal_id, check_marker=False, read_metadata=read_metadata, wait=wait)


def record_relocation_retirement(record: dict, retirement: dict) -> dict:
    return _save_source_backup(Path(record['source']), {**record, 'retirement': retirement})


def reserve_source_backup(source: Path, target: Path, *, journal_id: str, method: str = 'copy',
                          service_was_running: bool = False) -> dict:
    """Open the move's record before any cutover: which home is moving where, and how, with nothing changed yet.

    Whether the service was running is kept for the process that reports a move another process
    finished, which can no longer observe it.

    The source is not read here. A copy describes it by the one pass that copies it
    (:func:`record_copied_payload`); a rename records only what changes in place
    (:func:`record_rename_rewrites`). It stays the active home, unmarked, until the location
    record names the target.
    """
    from daecore.daemon.identity import runtime_fingerprint
    from daecore.paths import models_home
    from daecore.security.key_material import home_identity

    source, target = normalize_relocation_path(source), normalize_relocation_path(target)
    if file_probe.path_exists(source / SET_ASIDE_MARKER_NAME, follow_symlinks=False):
        raise RelocationStateError('the source already carries relocation authority')
    info = source.stat()
    model = models_home().resolve()
    model_relative = model.relative_to(source).as_posix() if model.is_relative_to(source) else None
    record = {
        'schema_version': backup.BACKUP_SCHEMA,
        'source': str(source), 'target': str(target), 'journal_id': journal_id, 'method': method,
        'service_was_running': service_was_running,
        'source_identity': [info.st_dev, info.st_ino],
        'removable': None, 'payload_bytes': None,
        'changes': [], 'external_leases': [], 'created_at': format_time(utc_now()),
        'target_identity': None, 'phase': 'prepared',
        'retained_target': None,
        'runtime_fingerprint': runtime_fingerprint(),
        'model_home_relative': model_relative,
        'external_model_home': str(model) if model_relative is None else None,
        'retirement': None,
        'home_id': home_identity(home=source),
    }
    return _save_source_backup(source, record, create=True)


def mark_source_moved(source: Path, *, journal_id: str) -> dict:
    """Mark the old copy as moved, once the location record names the target.

    From then on every store refuses it, and its removal can find the move's record from it.
    Marking twice is harmless, so recovery can finish a move that stopped right after this.
    """
    from daecore.storage.database import invalidate_path

    record = require_source_backup(source, journal_id=journal_id)
    marker = seal_relocation_marker(source=source, target=Path(record['target']), journal_id=journal_id,
                                    state='decaying', payload_sha256=None, reason='relocate-moved')
    with control_directory(source, trusted=True):
        # Written through work outside the folder, so an interrupted write leaves nothing in it.
        _publish(source, source / SET_ASIDE_MARKER_NAME, contents=relocation_marker_bytes(marker))
        if read_relocation_marker(source) != marker:
            raise RelocationStateError('the old copy\'s marker did not read back')
    if read_source_backup(source) != record:
        raise RelocationStateError('the old copy\'s marker does not lead to its relocation record')
    invalidate_path(source)
    return record


def bind_target_directory(source: Path, staging: Path, *, journal_id: str) -> None:
    record = require_source_backup(source, journal_id=journal_id)
    info = staging.stat()
    _save_source_backup(source, {**record, 'target_identity': [info.st_dev, info.st_ino]})


def record_relocation_phase(source: Path, *, journal_id: str, phase: str) -> None:
    record = require_source_backup(source, journal_id=journal_id)
    _save_source_backup(source, {**record, 'phase': phase})


def record_rollback_target(source: Path, *, journal_id: str, target: dict) -> None:
    record = require_source_backup(source, journal_id=journal_id)
    _save_source_backup(source, {**record, 'phase': 'rolled-back', 'retained_target': target})


def _change_entries(changes) -> list[dict]:
    entries = []
    for change in changes:
        contents = change.contents
        entries.append({
            'relative_path': change.relative_path,
            'kind': 'file' if contents is not None else 'symlink' if change.symlink_target is not None else 'removed',
            'size': len(contents) if contents is not None else None,
            'content_sha256': hashlib.sha256(contents).hexdigest() if contents is not None else None,
            'contents': base64.b64encode(contents).decode('ascii') if contents is not None else None,
            'symlink_target': change.symlink_target,
        })
    return entries


def _removable(source: Path, entries, *, model_home_relative: str | None) -> dict:
    """What may later be deleted from the old folder: what this move carried, and what it chose not to.

    Removal deletes nothing else, so a file that appears in the old folder after the copy pass,
    which the new folder therefore does not have, is never deleted. The runtimes and the package
    cache are Daecore's whole: each is one subtree, bytecode a running program adds included. The
    reserved log and lock names, and an earlier move's receipt, are Daecore's although no copy
    carries them.
    """
    from daecore.daemon.runtime import relocation_runtimes, runtime_copy_exclusions

    subtrees = ({runtime.relative_to(source).as_posix() for runtime in relocation_runtimes(source)}
                | runtime_copy_exclusions(source))
    subtrees = {value for value in subtrees
                if not any(value.startswith(f'{other}/') for other in subtrees)}
    paths = ({entry.relative_path for entry in entries} | backup.mutable_paths(model_home_relative)
             | {RELOCATION_RECEIPT_NAME})
    paths = {value for value in paths
             if not any(value == subtree or value.startswith(f'{subtree}/') for subtree in subtrees)}
    return {'paths': sorted(paths), 'subtrees': sorted(subtrees)}


def record_copied_payload(source: Path, *, journal_id: str, entries, changes=(), external_leases=()) -> dict:
    """Record what the one copy pass carried and what its owners will change in the copy.

    The changes are recorded before they are applied, so an undone move can still tell a copy
    that holds only its source's files and these replacements from one that holds anything else.
    A home too large to describe within the record's limit fails here, before anything is
    activated.
    """
    record = require_source_backup(source, journal_id=journal_id)
    return _save_source_backup(source, {
        **record,
        'removable': _removable(source, entries, model_home_relative=record['model_home_relative']),
        'payload_bytes': sum(entry.size or 0 for entry in entries if entry.kind == 'file'),
        'changes': _change_entries(changes),
        'external_leases': list(external_leases),
    }, reserve=_RECORD_GROWTH_RESERVE)


def record_rename_rewrites(source: Path, *, journal_id: str, changes=(), lease_moves=()) -> dict:
    """Record, before the rename, what changes in the home once it has its new name.

    A rename keeps every file's identity and changes only paths, so only what names an absolute
    path inside the home changes. Those inputs travel with the folder, so the record keeps the
    bytes, and recovery after the rename writes the same bytes again. The renamed folder is the
    source folder itself, so its identity is the target's.
    """
    record = require_source_backup(source, journal_id=journal_id)
    if record['method'] != 'rename':
        raise RelocationStateError('only a rename records its rewrites before it moves anything')
    return _save_source_backup(source, {
        **record, 'changes': _change_entries(changes), 'external_leases': list(lease_moves),
        'target_identity': record['source_identity'],
    }, reserve=_RECORD_GROWTH_RESERVE)


def recorded_changes(record: dict) -> tuple[CopiedPathChange, ...]:
    """The replacements the record holds, with their bytes."""
    return tuple(CopiedPathChange(entry['relative_path'], contents=backup.change_contents(entry),
                                  symlink_target=entry['symlink_target']) for entry in record['changes'])


def _is_recorded_directory(path: Path, identity: list[int]) -> bool:
    """Whether ``path`` is itself the directory the record names, not a link to it."""
    info = path.lstat()
    if file_probe.path_is_junction(path) or file_probe.path_is_symlink(path):
        return False
    return file_probe.path_is_dir(path) and [info.st_dev, info.st_ino] == identity


def renamed_record(journal_id: str) -> dict:
    """The record of a rename that happened: the folder at the target is the one that was the source."""
    record = read_relocation_record(journal_id)
    if record is None or record['method'] != 'rename':
        raise RelocationStateError('the renamed home has no record of its move')
    if not _is_recorded_directory(Path(record['target']), record['source_identity']):
        raise RelocationStateError('the folder at the target is not the one this move renamed')
    return record


def _write_change(root: Path, change: CopiedPathChange) -> TreeSnapshotEntry | None:
    """Write one recorded replacement under ``root``; return what the path now holds, ``None`` once removed."""
    path = root / change.relative_path
    with control_directory(path.parent, trusted=True):
        if change.contents is None and change.symlink_target is None:
            path.unlink(missing_ok=True)
            return None
        _publish(root, path, contents=change.contents, link=change.symlink_target)
        if change.contents is not None:
            return TreeSnapshotEntry(change.relative_path, 'file', size=len(change.contents),
                                     content_sha256=hashlib.sha256(change.contents).hexdigest())
        # The link is read as the system stores it, which is how a tree walk reads it too.
        return TreeSnapshotEntry(change.relative_path, 'symlink', symlink_target=os.readlink(path))


def apply_rename_rewrites(journal_id: str) -> None:
    """Write the recorded replacements into the renamed home and move its runtimes' model leases.

    Each step only states what the record says the result is, so repeating it after an
    interruption is harmless.
    """
    from daecore.inference.model.cache import apply_runtime_lease_moves

    record = renamed_record(journal_id)
    for change in recorded_changes(record):
        _write_change(Path(record['target']), change)
    apply_runtime_lease_moves(record['external_leases'])


def record_renamed_phase(journal_id: str, phase: str) -> None:
    record = renamed_record(journal_id)
    _save_source_backup(Path(record['source']), {**record, 'phase': phase})


def require_source_backup(source: Path, *, journal_id: str | None = None) -> dict:
    """The move's record, with the source still the directory it names.

    Contents are never read here: the offline fence keeps the source closed while it moves, and
    the copy is proved by reading it back, not by hashing the source again.
    """
    record = read_source_backup(source, journal_id=journal_id)
    if record is None or (journal_id is not None and record['journal_id'] != journal_id):
        raise RelocationStateError('the exact relocation source backup is unavailable')
    if not _is_recorded_directory(source, record['source_identity']):
        raise RelocationStateError('the relocation source directory identity changed')
    return record


def _require_unchanged(path: Path, expected: tuple | None) -> None:
    """Refuse a copied path that is no longer the file the copy pass wrote."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        if expected is not None:
            raise RelocationStateError('copied metadata disappeared before rebinding') from None
        return
    if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != expected:
        raise RelocationStateError('copied metadata changed before rebinding')


def apply_copy_changes(copy, changes, *, journal_id: str) -> dict[str, TreeSnapshotEntry | None]:
    """Write each recorded replacement into the copy; return what each changed path now holds.

    ``None`` means the path was removed. The caller folds these into what it expects to read
    back, so the bytes written here are proved by the same single read as everything copied.
    """
    record = require_source_backup(copy.source, journal_id=journal_id)
    if record['changes'] != _change_entries(changes):
        raise RelocationStateError('copied metadata differs from the journaled postimages')
    written: dict[str, TreeSnapshotEntry | None] = {}
    for change in changes:
        _require_unchanged(copy.destination / change.relative_path,
                           copy.destination_stamps.get(change.relative_path))
        written[change.relative_path] = _write_change(copy.destination, change)
    return written


def target_is_redundant(source: Path, target: Path, *, journal_id: str) -> bool:
    """Whether an unpublished copy holds nothing but its source's files and the recorded replacements.

    Only an undone move asks, to decide between discarding the copy and keeping it for review.
    It reads both trees, which the move itself never does.
    """
    record = require_source_backup(source, journal_id=journal_id)
    original = {entry.relative_path: asdict(entry) for entry in tree_snapshot_entries(
        source, label='relocation source',
        excluded_relative_paths=protected_exclusions(source, model_home_relative=record['model_home_relative']), allow_empty=True)}
    changed = {entry['relative_path']: entry for entry in record['changes']}
    for entry in tree_snapshot_entries(target, label='relocation target',
                                       excluded_relative_paths=protected_exclusions(target, model_home_relative=record['model_home_relative']), allow_empty=True):
        value = asdict(entry)
        if value != original.get(entry.relative_path) and value != changed.get(entry.relative_path):
            return False
    return True
