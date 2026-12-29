"""Current diagnostic evidence for metadata, janitor and presentation tests.

These fixtures declare a past verified publication; tests of the publication
boundary must use real commit_generation, rather than this fixture.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from daecore.operation_files.results import WorkResult
from daecore.storage.index import diagnostics


def maintained(base: Path) -> list[WorkResult]:
    """What one page of upkeep settled, without the records it only visited."""
    return [result for result in diagnostics.maintenance_page(base) if isinstance(result, WorkResult)]


def write_diagnostic(base: Path, content: str = 'failed index', *, sidecars=None,
                     age_days: float = 8, now: float | None = None, replacement: bool = True,
                     identity: str | None = None, clock_extended: bool = False, clock_sample=None):
    now = time.time() if now is None else now
    created = now - age_days * 86400
    identity = uuid.uuid4().hex if identity is None else identity
    source = base.name + '.gen-0001'
    primary = base.with_name(source + '.quarantined-' + identity)
    primary.parent.mkdir(parents=True, exist_ok=True)
    members = []
    for suffix, text in [*(sidecars or {}).items(), ('', content)]:
        path = Path(str(primary) + suffix)
        path.write_text(text, encoding='utf-8')
        members.append({'suffix': suffix, 'identity': list(diagnostics.file_identity(path))})
    directory = diagnostics.record_directory(base)
    directory.mkdir(exist_ok=True)
    enrollment = directory / 'enrollment.json'
    current = json.loads(enrollment.read_text(encoding='utf-8')) if enrollment.exists() else {
        'schema': diagnostics.SCHEMA, 'epoch': uuid.uuid4().hex,
        'clock': {'process': 'f' * 32, 'wall': created, 'monotonic': 1.0},
        'minimum_until': created + diagnostics.RETENTION_SECONDS, 'clock_extended': False,
    }
    if clock_sample is not None:
        current['clock'] = clock_sample
    if clock_extended:
        current['clock_extended'] = True
        current['minimum_until'] = max(current['minimum_until'], created + diagnostics.RETENTION_SECONDS)
    epoch = uuid.uuid4().hex
    if not replacement:
        epoch = current['epoch']
        if (directory / 'replacements' / (epoch + '.json')).exists():
            epoch = uuid.uuid4().hex
            current['epoch'] = epoch
    else:
        receipt = directory / 'replacements' / (epoch + '.json')
        receipt.parent.mkdir(exist_ok=True)
        receipt.write_text(json.dumps({
            'schema': diagnostics.SCHEMA, 'epoch': epoch,
            'replacement': {'generation': 1, 'schema_version': 1, 'verified_at': created,
                            'deadline': created + diagnostics.RETENTION_SECONDS},
            'clock': {'process': 'f' * 32, 'wall': created, 'monotonic': 1.0},
        }), encoding='utf-8')
    enrollment.write_text(json.dumps(current), encoding='utf-8')
    value = {
        'schema': diagnostics.SCHEMA, 'id': identity, 'base': base.name,
        'source': source, 'quarantine': primary.name, 'reason': 'Candidate failed verification.',
        'created_at': created, 'members': members, 'state': 'retained',
        'replacement_epoch': epoch, 'closed_at': None,
    }
    path = diagnostics.record_directory(base) / f'{source}-{identity}.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return diagnostics.read_record(base, path)
