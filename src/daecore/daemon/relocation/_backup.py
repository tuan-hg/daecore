"""The sealed record of one home move and its ordered validation rules."""
from __future__ import annotations

import base64
import binascii
import hashlib
from pathlib import Path

from daecore.daemon.relocation.state import (
    RELOCATION_CONTROL_PATHS,
    normalize_relocation_path,
    relocation_paths_equal,
)
from daecore.relay_support.protocol import canonical_json_bytes, is_lower_hex
from daecore.time_utils import parse_time
from daecore.tree_copy import CopiedPathChange

BACKUP_SCHEMA = 9

# How the home moves: copied and read back, or renamed in place on its own filesystem.
METHODS = frozenset({'copy', 'rename'})


_BACKUP_KEYS = {
    'schema_version', 'source', 'target', 'journal_id', 'method', 'service_was_running', 'source_identity',
    'removable', 'payload_bytes', 'changes', 'external_leases', 'created_at', 'backup_hash',
    'target_identity', 'phase',
    'retained_target',
    'runtime_fingerprint',
    'model_home_relative',
    'external_model_home',
    'retirement',
    'home_id',
}


def seal_record(record: dict) -> dict:
    fields = {key: value for key, value in record.items() if key != 'backup_hash'}
    return {**fields, 'backup_hash': hashlib.sha256(canonical_json_bytes(fields)).hexdigest()}


def mutable_paths(model_home_relative: str | None) -> frozenset[str]:
    """Reserved diagnostic names remain meaningful after the original home is gone."""
    from daecore.observability.event_log import DAEMON_EVENTS_FILENAME
    from daecore.observability.operation_status import (
        COMMAND_HISTORY_FILENAME,
        RUNTIME_VERIFIED_FILENAME,
    )
    from daecore.observability.rotate import DEFAULT_MAX_ROLLS
    from daecore.path_lock import lock_path_for

    diagnostic_logs = (DAEMON_EVENTS_FILENAME, COMMAND_HISTORY_FILENAME)
    diagnostics = {'daemon.lock', RUNTIME_VERIFIED_FILENAME, *diagnostic_logs,
                   *(lock_path_for(Path(name)).name for name in diagnostic_logs),
                   *(f'{name}.{roll}' for name in diagnostic_logs for roll in range(1, DEFAULT_MAX_ROLLS + 1))}
    if model_home_relative is not None:
        from daecore.inference.model.cache import cache_lock_path

        diagnostics.add(cache_lock_path(root=Path(model_home_relative)).as_posix())
    return frozenset(diagnostics)


def _validate_envelope(record):
    if (not isinstance(record, dict)
            or set(record) != _BACKUP_KEYS
            or type(record['schema_version']) is not int
            or record['schema_version'] != BACKUP_SCHEMA):
        raise ValueError('invalid source-preimage binding')


def _validate_source_identity(record, source):
    if (not _valid_directory_identity(record['source_identity'])
            or not relocation_paths_equal(record['source'], source)
            or record['target'] != str(normalize_relocation_path(Path(record['target'])))):
        raise ValueError('invalid source-preimage binding')


def _validate_seal(record):
    # The source is described by the one pass that copies it, so a record opened before the
    # copy does not yet say what the old folder holds.
    if (not is_lower_hex(record['journal_id'], 32)
            or record['method'] not in METHODS
            or type(record['service_was_running']) is not bool
            or (record['method'] == 'copy' and record['removable'] is None and record['phase'] in {'copied', 'activated'})
            # A rename leaves no old folder, so there is never anything for removal to delete.
            or (record['method'] == 'rename' and record['removable'] is not None)
            or not is_lower_hex(record['runtime_fingerprint'], 32)
            or parse_time(record['created_at']) is None
            or seal_record(record) != record):
        raise ValueError('invalid source-preimage binding')


def _validate_collections(record):
    if not isinstance(record['external_leases'], list) or not isinstance(record['changes'], list):
        raise ValueError('invalid source-preimage binding')


def _validate_removable(record):
    """What removal may delete from the old folder: sorted, confined relative paths, or nothing yet."""
    removable, size = record['removable'], record['payload_bytes']
    if removable is None:
        if size is not None:
            raise ValueError('invalid removal list')
        return
    if (not isinstance(removable, dict) or set(removable) != {'paths', 'subtrees'}
            or type(size) is not int or size < 0):
        raise ValueError('invalid removal list')
    for values in removable.values():
        if (not isinstance(values, list) or any(not isinstance(value, str) for value in values)
                or values != sorted(set(values))
                or any(CopiedPathChange(value).relative_path != value for value in values)):
            raise ValueError('invalid removal list')


def _validate_phase(record):
    if (record['retirement'] is not None and (not isinstance(record['retirement'], dict))
            or record['home_id'] is not None and (not is_lower_hex(record['home_id'], 32))
            or record['phase'] not in {'prepared', 'copied', 'activated', 'rolled-back'}
            or record['target_identity'] is not None and not _valid_directory_identity(record['target_identity'])):
        raise ValueError('invalid source-preimage binding')


def _validate_retained_target(record):
    retained = record['retained_target']
    if retained is not None:
        from daecore.daemon.relocation.state import relocation_staging_path

        if (not isinstance(retained, dict)
                or set(retained) != {'path', 'identity', 'sha256', 'disposition'}
                or record['phase'] != 'rolled-back'
                or retained['disposition'] not in {'absent', 'foreign', 'redundant', 'preserved'}):
            raise ValueError('invalid retained target evidence')
        if retained['disposition'] == 'absent':
            valid = all(retained[key] is None for key in ('path', 'identity', 'sha256'))
        else:
            valid = (retained['path'] in {record['target'], str(relocation_staging_path(Path(record['target'])))}
                     and _valid_directory_identity(retained['identity'])
                     and (retained['sha256'] is None or is_lower_hex(retained['sha256'], 64)))
        if not valid:
            raise ValueError('invalid retained target binding')


def _validate_marker(record, journal_id, marker):
    """The old copy's marker, when it has one, names this record's move."""
    if record['journal_id'] != journal_id or (marker is not None and (
            marker.journal_id != journal_id
            or not relocation_paths_equal(marker.source, record['source'])
            or not relocation_paths_equal(marker.target, record['target']))):
        raise ValueError('the old copy\'s marker does not match its relocation record')


def _validate_retirement_summary(record):
    retirement = record['retirement']
    if retirement is not None and (
        not is_lower_hex(retirement.get('operation'), 32) or type(retirement.get('released')) is not bool
    ):
        raise ValueError('relocation retirement completion is invalid')


def _validate_model_custody(record, source):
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


def _validate_changes(record):
    model = record['model_home_relative']
    paths = set()
    reserved = RELOCATION_CONTROL_PATHS | mutable_paths(model)
    for entry in record['changes']:
        if not isinstance(entry, dict) or set(entry) != {'relative_path', 'kind', 'size', 'content_sha256', 'contents',
                                                         'symlink_target'}:
            raise ValueError('invalid copied metadata postimage')
        path = CopiedPathChange(entry['relative_path']).relative_path
        parts = Path(path).parts
        if path in paths or path in reserved or (parts[0] == 'runtime' and '__pycache__' in parts):
            raise ValueError('duplicate or reserved copied metadata path')
        paths.add(path)
        if not _valid_change_content(entry):
            raise ValueError('invalid copied metadata postimage')


def change_contents(entry) -> bytes | None:
    """A recorded replacement's bytes: a renamed home's inputs are gone, so the record keeps them."""
    if entry['contents'] is None:
        return None
    try:
        return base64.b64decode(entry['contents'], validate=True)
    except (binascii.Error, TypeError, ValueError):
        raise ValueError('invalid copied metadata postimage') from None


def _valid_change_content(entry):
    if entry['kind'] == 'file':
        contents = change_contents(entry) if isinstance(entry['contents'], str) else None
        valid = (type(entry['size']) is int and entry['size'] >= 0
                 and is_lower_hex(entry['content_sha256'], 64) and entry['symlink_target'] is None
                 and contents is not None and len(contents) == entry['size']
                 and hashlib.sha256(contents).hexdigest() == entry['content_sha256'])
    elif entry['kind'] == 'symlink':
        valid = (entry['size'] is None and entry['content_sha256'] is None and entry['contents'] is None
                 and isinstance(entry['symlink_target'], str) and bool(entry['symlink_target']))
    else:
        valid = entry['kind'] == 'removed' and all(
            entry[key] is None for key in ('size', 'content_sha256', 'contents', 'symlink_target'))
    return valid



def validate_record(record, source: Path, journal_id: str, marker) -> dict:
    _validate_envelope(record)
    _validate_source_identity(record, source)
    _validate_seal(record)
    _validate_collections(record)
    _validate_removable(record)
    _validate_phase(record)
    _validate_retained_target(record)
    _validate_marker(record, journal_id, marker)
    _validate_retirement_summary(record)
    _validate_model_custody(record, source)
    _validate_changes(record)
    return record


def _valid_directory_identity(value) -> bool:
    return (isinstance(value, list) and len(value) == 2
            and all(type(part) is int and part >= 0 for part in value)
            and bool(value[1]))
