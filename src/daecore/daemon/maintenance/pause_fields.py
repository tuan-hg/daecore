"""The fields a running daemon reads from a pause a later release may have started.

A daemon serves until something pauses it, so the updater it meets can be any number of releases newer
than it is. The strict validators stay with each record's owner, which writes and recovers it. A running
daemon needs only the fields below, which every release keeps writing, so it accepts a newer schema and
added fields, and checks no hash it might not know how to recompute.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore.daemon.maintenance.intent import (
    MaintenanceIntentIntegrityError,
    maintenance_intent_path,
)
from daecore.daemon.maintenance.manifest import (
    MaintenanceManifestIntegrityError,
    maintenance_manifest_path,
)


@dataclass(frozen=True)
class IntentFields:
    operation: str
    correlation_id: str
    intent_hash: str


@dataclass(frozen=True)
class ManifestFields:
    operation_id: str
    operation_type: str
    manifest_hash: str
    intent_hash: str
    intent_correlation_id: str
    phase: str
    recovery_lineage: list
    original_owner_pid: int
    original_owner_start_identity: str
    frozen_identity: dict | None


_CHECKED_TYPES = {'str': str, 'int': int, 'list': list, 'dict | None': (dict, type(None))}


def _read(path: Path, record: type, name: str, error: type[Exception]) -> Any:
    from daecore.private_files import read_control_bytes

    try:
        raw = read_control_bytes(path, max_bytes=4 * 1024 * 1024)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise error(f'cannot read maintenance {name}: {exception_text.reason(exc)}') from exc
    try:
        value = json.loads(raw.decode('utf-8'))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise error(f'maintenance {name} is not valid JSON') from exc
    if not isinstance(value, dict):
        raise error(f'maintenance {name} root is not an object')
    for field in fields(record):
        if not isinstance(value.get(field.name), _CHECKED_TYPES[field.type]):
            raise error(f'maintenance {name} has no usable {field.name}')
    return record(**{field.name: value[field.name] for field in fields(record)})


def read_intent_fields() -> IntentFields | None:
    return _read(maintenance_intent_path(), IntentFields, 'intent', MaintenanceIntentIntegrityError)


def read_manifest_fields() -> ManifestFields | None:
    return _read(maintenance_manifest_path(), ManifestFields, 'manifest', MaintenanceManifestIntegrityError)


__all__ = [
    'IntentFields',
    'ManifestFields',
    'read_intent_fields',
    'read_manifest_fields',
]
