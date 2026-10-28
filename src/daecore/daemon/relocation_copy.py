"""Source-preimage authority and journaled metadata changes for home copies."""
from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import asdict
from pathlib import Path

from daecore import file_probe, home_activation
from daecore._atomic_file import publication_area
from daecore.daemon.relocation_state import (
    RELOCATION_BACKUP_METADATA_MAX_BYTES,
    RELOCATION_CONTROL_PATHS,
    RELOCATION_MARKER_NAME,
    RelocationStateError,
    normalize_relocation_path,
    relocation_paths_equal,
)
from daecore.lifecycle_gate import lifecycle_state_dir
from daecore.operation_files import WorkArea, replace_file, sync_parent
from daecore.operations.rollback_snapshot import tree_snapshot_entries, tree_snapshot_sha256
from daecore.private_files import control_directory, open_private, read_control_bytes
from daecore.relay_support.protocol import canonical_json_bytes, is_lower_hex
from daecore.time_utils import format_time, parse_time, utc_now
from daecore.tree_copy import CopiedPathChange

_BACKUP_SCHEMA = 2
_BACKUP_KEYS = {
    'schema_version', 'retired', 'reason', 'source', 'target', 'journal_id', 'source_identity',
    'payload_sha256', 'activation', 'changes', 'external_leases', 'created_at', 'backup_hash',
    'target_identity', 'phase',
    'retained_target',
    'runtime_fingerprint',
    'model_home_relative',
    'external_model_home',
    'host_changes',
    'retirement',
    'home_id',
}


def relocation_work_home() -> Path:
    """Keep operation evidence outside every home that it may activate."""
    return lifecycle_state_dir() / 'relocations'


def relocation_record_path(journal_id: str) -> Path:
    if not is_lower_hex(journal_id, 32):
        raise RelocationStateError('relocation journal identity is invalid')
    return WorkArea(relocation_work_home()).root / f'relocation-{journal_id}'


def _locator(record: dict) -> dict:
    fields = {key: record[key] for key in (
        'schema_version', 'retired', 'reason', 'source', 'target', 'journal_id', 'source_identity',
    )}
    return _seal(fields)


def _mutable_paths(model_home_relative: str | None) -> frozenset[str]:
    """Reserved diagnostic names remain meaningful after the original home is gone."""
    from daecore.observability.event_log import DAEMON_EVENTS_FILENAME
    from daecore.observability.operation_status import COMMAND_HISTORY_FILENAME
    from daecore.observability.rotate import DEFAULT_MAX_ROLLS
    from daecore.path_lock import lock_path_for

    diagnostic_logs = (DAEMON_EVENTS_FILENAME, COMMAND_HISTORY_FILENAME)
    diagnostics = {'daemon.lock', *diagnostic_logs, *(lock_path_for(Path(name)).name for name in diagnostic_logs),
                   *(f'{name}.{roll}' for name in diagnostic_logs for roll in range(1, DEFAULT_MAX_ROLLS + 1))}
    if model_home_relative is not None:
        from daecore.inference.model.cache import cache_lock_path

        diagnostics.add(cache_lock_path(root=Path(model_home_relative)).as_posix())
    return frozenset(diagnostics)


def protected_exclusions(root: Path, *, model_home_relative: str | None) -> frozenset[str]:
    """Process locks and mutable diagnostics are not rollback data authority."""
    from daecore.daemon.runtime import runtime_copy_exclusions

    diagnostics = _mutable_paths(model_home_relative)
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


def _seal(record: dict) -> dict:
    fields = {key: value for key, value in record.items() if key != 'backup_hash'}
    return {**fields, 'backup_hash': hashlib.sha256(canonical_json_bytes(fields)).hexdigest()}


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


def _save_source_backup(source: Path, record: dict, *, create: bool = False) -> dict:
    sealed = _seal(record)
    raw = canonical_json_bytes(sealed) + b'\n'
    if len(raw) > RELOCATION_BACKUP_METADATA_MAX_BYTES:
        raise RelocationStateError('relocation backup exceeds its metadata budget')
    area = WorkArea(relocation_work_home())
    path = relocation_record_path(record['journal_id'])
    if not create:
        context = area.open(path, timeout=0)
    else:
        context = area.allocate('relocation', work_id=record['journal_id'], state='retained',
                                reason='Relocation is awaiting verified completion.', reference=str(source))
    with context as group:
        if group.reference != str(source):
            raise RelocationStateError('relocation evidence belongs to another source')
        _publish(area.home, group.payload, contents=raw)
    if read_source_backup(source, journal_id=record['journal_id'], check_locator=False) != sealed:
        raise RelocationStateError('relocation backup did not read back')
    return sealed


def read_source_backup(source: Path, *, journal_id: str | None = None, check_locator: bool = True,
                       read_metadata=None) -> dict | None:
    source = normalize_relocation_path(source)
    marker = source / RELOCATION_MARKER_NAME
    try:
        locator = None
        if check_locator and file_probe.path_exists(marker, follow_symlinks=False):
            with control_directory(source, trusted=True):
                locator = json.loads(read_control_bytes(marker, max_bytes=16384))
            if not isinstance(locator, dict) or locator.get('reason') != 'relocate-backup':
                if journal_id is not None:
                    raise ValueError('source has another relocation marker')
                return None
            if journal_id is None:
                journal_id = locator['journal_id']
        elif journal_id is None:
            return None
        area = WorkArea(relocation_work_home())
        path = relocation_record_path(journal_id)
        if not file_probe.path_exists(path, follow_symlinks=False):
            if locator is not None:
                raise ValueError('the source locator has no owned relocation record')
            return None
        with area.open(path, timeout=0) as group:
            if group.reference is None or not relocation_paths_equal(group.reference, source):
                raise ValueError('relocation work reference names another source')
            reader = read_control_bytes if read_metadata is None else read_metadata
            raw = reader(group.payload, max_bytes=RELOCATION_BACKUP_METADATA_MAX_BYTES)
        record = json.loads(raw)
        if (not isinstance(record, dict) or set(record) != _BACKUP_KEYS or type(record['schema_version']) is not int
                or record['schema_version'] != _BACKUP_SCHEMA or record['retired'] is not True
                or record['reason'] != 'relocate-backup'
                or not isinstance(record['source_identity'], list) or len(record['source_identity']) != 2
                or any(type(value) is not int or value < 0 for value in record['source_identity'])
                or not record['source_identity'][1]
                or not relocation_paths_equal(record['source'], source)
                or record['target'] != str(normalize_relocation_path(Path(record['target'])))
                or not is_lower_hex(record['journal_id'], 32)
                or not is_lower_hex(record['payload_sha256'], 64)
                or not is_lower_hex(record['runtime_fingerprint'], 32)
                or parse_time(record['created_at']) is None or _seal(record) != record
                or not isinstance(record['external_leases'], list)
                or not isinstance(record['changes'], list)
                or not isinstance(record['host_changes'], list)
                or (record['retirement'] is not None and not isinstance(record['retirement'], dict))
                or (record['home_id'] is not None and not is_lower_hex(record['home_id'], 32))
                or record['phase'] not in {'prepared', 'copied', 'activated', 'rolled-back'}
                or (record['target_identity'] is not None and (
                    not isinstance(record['target_identity'], list) or len(record['target_identity']) != 2
                    or any(type(value) is not int or value < 0 for value in record['target_identity'])
                    or not record['target_identity'][1]))):
            raise ValueError('invalid source-preimage binding')
        retained = record['retained_target']
        if retained is not None:
            from daecore.daemon.relocation_state import relocation_staging_path

            if (not isinstance(retained, dict)
                    or set(retained) != {'path', 'identity', 'sha256', 'disposition'}
                    or record['phase'] != 'rolled-back'
                    or retained['disposition'] not in {'absent', 'foreign', 'redundant', 'preserved'}):
                raise ValueError('invalid retained target evidence')
            if retained['disposition'] == 'absent':
                valid = all(retained[key] is None for key in ('path', 'identity', 'sha256'))
            else:
                valid = (retained['path'] in {record['target'], str(relocation_staging_path(Path(record['target'])))}
                         and isinstance(retained['identity'], list) and len(retained['identity']) == 2
                         and all(type(value) is int and value >= 0 for value in retained['identity'])
                         and retained['identity'][1] > 0
                         and (retained['sha256'] is None or is_lower_hex(retained['sha256'], 64)))
            if not valid:
                raise ValueError('invalid retained target binding')
        if record['journal_id'] != journal_id or (locator is not None and locator != _locator(record)):
            raise ValueError('source locator does not match its relocation record')
        retirement = record['retirement']
        if retirement is not None and (
            not is_lower_hex(retirement.get('operation'), 32) or type(retirement.get('released')) is not bool
        ):
            raise ValueError('relocation retirement completion is invalid')
        model = record['model_home_relative']
        if model is not None and model != '.':
            CopiedPathChange(model)  # Same normalized, confined relative-path contract.
        external_model = record['external_model_home']
        if model is not None:
            if external_model is not None:
                raise ValueError('model custody cannot be both internal and external')
        elif (not isinstance(external_model, str) or not Path(external_model).is_absolute()
              or Path(external_model).is_relative_to(source)
              or external_model != str(normalize_relocation_path(Path(external_model)))):
            raise ValueError('external model custody is invalid')
        paths = set()
        reserved = RELOCATION_CONTROL_PATHS | _mutable_paths(model)
        for entry in record['changes']:
            if not isinstance(entry, dict) or set(entry) != {'relative_path', 'kind', 'size', 'content_sha256', 'symlink_target'}:
                raise ValueError('invalid copied metadata postimage')
            path = CopiedPathChange(entry['relative_path']).relative_path
            parts = Path(path).parts
            if path in paths or path in reserved or (parts[0] == 'runtime' and '__pycache__' in parts):
                raise ValueError('duplicate or reserved copied metadata path')
            paths.add(path)
            if entry['kind'] == 'file':
                valid = (type(entry['size']) is int and entry['size'] >= 0
                         and is_lower_hex(entry['content_sha256'], 64) and entry['symlink_target'] is None)
            elif entry['kind'] == 'symlink':
                valid = (entry['size'] is None and entry['content_sha256'] is None
                         and isinstance(entry['symlink_target'], str) and bool(entry['symlink_target']))
            else:
                valid = entry['kind'] == 'removed' and all(entry[key] is None for key in ('size', 'content_sha256', 'symlink_target'))
            if not valid:
                raise ValueError('invalid copied metadata postimage')
        return record
    except (OSError, ValueError, TypeError, KeyError, RecursionError, RuntimeError) as exc:
        raise RelocationStateError(f'relocation source backup is unreadable or unsupported: {exc}') from exc


def read_relocation_record(journal_id: str, *, read_metadata=None) -> dict | None:
    """Read completed evidence independently of later source-path occupants."""
    area = WorkArea(relocation_work_home())
    path = relocation_record_path(journal_id)
    if not file_probe.path_exists(path, follow_symlinks=False):
        return None
    with area.open(path, timeout=0) as group:
        source = Path(group.reference)
    return read_source_backup(source, journal_id=journal_id, check_locator=False, read_metadata=read_metadata)


def record_relocation_retirement(record: dict, retirement: dict) -> dict:
    return _save_source_backup(Path(record['source']), {**record, 'retirement': retirement})


def reserve_source_backup(source: Path, target: Path, *, journal_id: str, activation, host_changes=()) -> dict:
    """Record the independent original files before authorizing any cutover."""
    from daecore.daemon.identity import runtime_fingerprint
    from daecore.paths import models_home
    from daecore.security.key_material import home_identity
    from daecore.setup.relocation import host_changes_payload

    source, target = normalize_relocation_path(source), normalize_relocation_path(target)
    if file_probe.path_exists(source / RELOCATION_MARKER_NAME, follow_symlinks=False):
        raise RelocationStateError('the source already carries relocation authority')
    info = source.stat()
    model = models_home().resolve()
    model_relative = model.relative_to(source).as_posix() if model.is_relative_to(source) else None
    record = {
        'schema_version': _BACKUP_SCHEMA, 'retired': True, 'reason': 'relocate-backup',
        'source': str(source), 'target': str(target), 'journal_id': journal_id,
        'source_identity': [info.st_dev, info.st_ino],
        'payload_sha256': protected_payload_sha256(source, model_home_relative=model_relative),
        'activation': home_activation.activation_plan_payload(activation) if activation is not None else None,
        'changes': [], 'external_leases': [], 'created_at': format_time(utc_now()),
        'target_identity': None, 'phase': 'prepared',
        'retained_target': None,
        'runtime_fingerprint': runtime_fingerprint(),
        'model_home_relative': model_relative,
        'external_model_home': str(model) if model_relative is None else None,
        'host_changes': host_changes_payload(host_changes),
        'retirement': None,
        'home_id': home_identity(home=source),
    }
    raw = canonical_json_bytes(_seal(record))
    if len(raw) > RELOCATION_BACKUP_METADATA_MAX_BYTES:
        raise RelocationStateError('relocation activation backup exceeds its metadata budget; source and profiles are unchanged')
    return _save_source_backup(source, record, create=True)


def seal_source_backup(source: Path, *, journal_id: str) -> dict:
    from daecore.storage.database import invalidate_path

    record = require_source_backup(source, journal_id=journal_id)
    with control_directory(source, trusted=True):
        _publish(source, source / RELOCATION_MARKER_NAME, contents=canonical_json_bytes(_locator(record)) + b'\n')
    if read_source_backup(source) != record:
        raise RelocationStateError('source backup locator did not read back')
    invalidate_path(source)
    return record


def bind_target_directory(source: Path, staging: Path) -> None:
    record = require_source_backup(source)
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
            'symlink_target': change.symlink_target,
        })
    return entries


def bind_copy_changes(source: Path, changes, *, external_leases=()) -> dict:
    record = require_source_backup(source)
    return _save_source_backup(source, {**record, 'changes': _change_entries(changes),
                                        'external_leases': list(external_leases)})


def require_source_backup(source: Path, *, journal_id: str | None = None) -> dict:
    record = read_source_backup(source, journal_id=journal_id)
    if record is None or (journal_id is not None and record['journal_id'] != journal_id):
        raise RelocationStateError('the exact relocation source backup is unavailable')
    info = source.lstat()
    if (not file_probe.path_is_dir(source) or file_probe.path_is_junction(source)
            or file_probe.path_is_symlink(source) or record['source_identity'] != [info.st_dev, info.st_ino]):
        raise RelocationStateError('the relocation source directory identity changed')
    if protected_payload_sha256(source, model_home_relative=record['model_home_relative']) != record['payload_sha256']:
        raise RelocationStateError('the relocation source changed after its preimage was sealed')
    return record


def apply_copy_changes(copy, changes) -> None:
    record = require_source_backup(copy.source)
    if record['changes'] != _change_entries(changes):
        raise RelocationStateError('copied metadata differs from the journaled postimages')
    for change in changes:
        path = copy.destination / change.relative_path
        expected = copy.destination_stamps.get(change.relative_path)
        try:
            info = path.lstat()
        except FileNotFoundError:
            if expected is not None:
                raise RelocationStateError('copied metadata disappeared before rebinding') from None
        else:
            current = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            if current != expected:
                raise RelocationStateError('copied metadata changed before rebinding')
        with control_directory(path.parent, trusted=True):
            if change.contents is None and change.symlink_target is None:
                path.unlink(missing_ok=True)
            else:
                _publish(copy.destination, path, contents=change.contents, link=change.symlink_target)


def target_is_redundant(source: Path, target: Path, *, journal_id: str) -> bool:
    record = require_source_backup(source, journal_id=journal_id)
    original = {entry.relative_path: asdict(entry) for entry in tree_snapshot_entries(
        source, label='relocation source backup',
        excluded_relative_paths=protected_exclusions(source, model_home_relative=record['model_home_relative']), allow_empty=True)}
    changed = {entry['relative_path']: entry for entry in record['changes']}
    for entry in tree_snapshot_entries(target, label='relocation target',
                                       excluded_relative_paths=protected_exclusions(target, model_home_relative=record['model_home_relative']), allow_empty=True):
        value = asdict(entry)
        if value != original.get(entry.relative_path) and value != changed.get(entry.relative_path):
            return False
    return True


def reactivate_source(source: Path, *, journal_id: str) -> None:
    from daecore.storage.database import invalidate_path

    record = require_source_backup(source, journal_id=journal_id)
    # Retained target runtimes may still be executing, including this recovery
    # process. Their model leases survive until the runtime owner retires them.
    marker = source / RELOCATION_MARKER_NAME
    if file_probe.path_exists(marker, follow_symlinks=False):
        with control_directory(source, trusted=True):
            if json.loads(read_control_bytes(marker, max_bytes=16384)) != _locator(record):
                raise RelocationStateError('the source marker belongs to another operation')
            marker.unlink()
            sync_parent(marker)
            invalidate_path(source)
