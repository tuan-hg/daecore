"""Owned failed-index evidence and replacement-qualified calendar retention.

Generation producers and maintenance hold the generation lease for writes.
Observation and planning only read these records; file age is never authority.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import sys
import time
import uuid
from dataclasses import dataclass
from heapq import nsmallest
from pathlib import Path

from daecore import file_probe
from daecore._atomic_file import publish_bytes
from daecore.file_read import read_bounded_regular
from daecore.operation_files import WorkError, WorkResult
from daecore.private_files import control_directory

SCHEMA = 1
RETENTION_SECONDS = 7 * 86400.0
_MAX_RECORD_BYTES = 16 * 1024
_MAX_RECORDS = 4096
_CLOCK_INSTANCE = uuid.uuid4().hex
# QPC already includes suspend on Windows. Linux and Darwin need their
# suspend-aware clocks instead of Python's ordinary monotonic clock.
_ELAPSED_CLOCK = time.CLOCK_MONOTONIC_RAW if sys.platform == 'darwin' else getattr(time, 'CLOCK_BOOTTIME', None)
_CLOCK_TOLERANCE_SECONDS = 5.0
_SUFFIXES = ('-wal', '-shm', '')
_CURSOR_NAME = 'cleanup-cursor.json'
_ENROLLMENT_NAME = 'enrollment.json'
_REPLACEMENTS_NAME = 'replacements'


def record_directory(base: Path) -> Path:
    return base.with_name(base.name + '.diagnostics')


def _clock():
    elapsed = time.monotonic() if _ELAPSED_CLOCK is None else time.clock_gettime(_ELAPSED_CLOCK)
    return {'process': _CLOCK_INSTANCE, 'wall': time.time(), 'monotonic': elapsed}


def _finite(value):
    # Check magnitude before converting a JSON integer to a C double.
    # Calendar observations must also fit datetime's supported UTC range.
    return type(value) in (int, float) and 0 <= value <= 253402300799 and math.isfinite(value)


def _uuid(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{32}', value) is not None


def _valid_clock(clock):
    return (isinstance(clock, dict) and set(clock) == {'process', 'wall', 'monotonic'}
            and _uuid(clock['process']) and _finite(clock['wall']) and _finite(clock['monotonic']))


def _valid_replacement(replacement, clock):
    return (isinstance(replacement, dict) and set(replacement) == {'generation', 'schema_version', 'verified_at', 'deadline'}
            and type(replacement['generation']) is int and replacement['generation'] >= 1
            and type(replacement['schema_version']) is int and replacement['schema_version'] >= 1
            and _finite(replacement['verified_at']) and _finite(replacement['deadline'])
            and replacement['deadline'] >= replacement['verified_at'] + RETENTION_SECONDS
            and _valid_clock(clock))


def _read_bytes(path: Path, *, max_bytes=_MAX_RECORD_BYTES):
    with control_directory(path.parent, trusted=True):
        if path.lstat().st_nlink != 1:
            raise WorkError('diagnostic control metadata is shared with another file')
        return read_bounded_regular(path, max_bytes=max_bytes, root=path.parent)


def _other_version(value) -> bool:
    """Whether a control file was written by another Daecore version."""
    return isinstance(value, dict) and type(value.get('schema')) is int and value['schema'] != SCHEMA


def _read_enrollment(base: Path):
    try:
        raw = _read_bytes(record_directory(base) / _ENROLLMENT_NAME, max_bytes=1024)
    except FileNotFoundError:
        return None, None
    try:
        value = json.loads(raw)
        if _other_version(value):
            # A new enrollment replaces it; its retention clock restarts, so evidence only stays longer.
            return None, hashlib.sha256(raw).hexdigest()
        if (not isinstance(value, dict) or set(value) != {'schema', 'epoch', 'clock', 'minimum_until', 'clock_extended'}
                or type(value['schema']) is not int or not _uuid(value['epoch'])
                or not _valid_clock(value['clock']) or not _finite(value['minimum_until'])
                or type(value['clock_extended']) is not bool):
            raise ValueError('invalid enrollment')
    except (ValueError, TypeError, RecursionError) as exc:
        raise WorkError('diagnostic enrollment is unreadable or unsupported') from exc
    return value, hashlib.sha256(raw).hexdigest()


def _replacement_path(base: Path, epoch: str) -> Path:
    return record_directory(base) / _REPLACEMENTS_NAME / (epoch + '.json')


def _enroll(base: Path) -> str:
    """Join only an unverified batch; success cannot qualify a later failure."""
    current, previous = _read_enrollment(base)
    if current is not None:
        try:
            _replacement_path(base, current['epoch']).lstat()
        except FileNotFoundError:
            return current['epoch']
    epoch = uuid.uuid4().hex
    sample = _clock()
    value = {**current, 'epoch': epoch} if current else {
        'schema': SCHEMA, 'epoch': epoch, 'clock': sample,
        'minimum_until': sample['wall'] + RETENTION_SECONDS, 'clock_extended': False,
    }
    if not _valid_clock(value['clock']) or not _finite(value['minimum_until']):
        raise WorkError('the current clock cannot establish diagnostic retention')
    raw = json.dumps(value, allow_nan=False).encode('utf-8')
    with control_directory(record_directory(base), create=True, trusted=True):
        if not publish_bytes(record_directory(base) / _ENROLLMENT_NAME, raw,
                             overwrite=previous is not None, replaces=previous):
            raise WorkError('diagnostic enrollment changed before publication')
    return epoch


def _read_replacement(base: Path, epoch: str):
    try:
        raw = _read_bytes(_replacement_path(base, epoch))
    except FileNotFoundError:
        return None
    try:
        value = json.loads(raw)
        if _other_version(value):
            return None  # Unverified, so the batch keeps its evidence.
        if (not isinstance(value, dict) or set(value) != {'schema', 'epoch', 'replacement', 'clock'}
                or type(value['schema']) is not int or value['epoch'] != epoch
                or not _valid_replacement(value['replacement'], value['clock'])):
            raise ValueError('invalid replacement observation')
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise WorkError('verified diagnostic replacement evidence is unreadable or unsupported') from exc
    return value, hashlib.sha256(raw).hexdigest()


def file_identity(path: Path) -> tuple[int, int, int, int] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (not stat.S_ISREG(info.st_mode) or not info.st_ino
            or getattr(info, 'st_file_attributes', 0) & 0x400):
        raise WorkError(f'diagnostic member is linked or has no stable file identity: {path}')
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


@dataclass(frozen=True)
class Diagnostic:
    path: Path
    value: dict
    digest: str
    evidence: dict | None = None
    retention: dict | None = None

    @property
    def replacement(self):
        if self.evidence is None:
            return None
        replacement = self.evidence['replacement']
        minimum = self.retention['minimum_until'] if self.retention else 0
        return {**replacement, 'deadline': max(replacement['deadline'], minimum)}

    @property
    def clock(self):
        return self.retention['clock'] if self.retention is not None else None

    @property
    def clock_extended(self):
        return bool(self.retention and self.retention['clock_extended'])

    @property
    def base(self):
        return self.path.parent.parent / self.value['base']

    @property
    def primary(self):
        return self.base.parent / self.value['quarantine']

    @property
    def members(self):
        return tuple((Path(str(self.primary) + item['suffix']), tuple(item['identity']))
                     for item in self.value['members'])


def _validate(base: Path, path: Path, value):
    if (not isinstance(value, dict) or set(value) != {
        'schema', 'id', 'base', 'source', 'quarantine', 'reason', 'created_at', 'members',
        'state', 'replacement_epoch', 'closed_at',
    } or type(value['schema']) is not int or value['schema'] != SCHEMA
            or not _uuid(value['id']) or not _uuid(value['replacement_epoch'])
            or value['base'] != base.name or value['state'] not in {'moving', 'retained', 'removed'}
            or not isinstance(value['source'], str)
            or not re.fullmatch(re.escape(base.name) + r'\.gen-\d+', value['source'])
            or value['quarantine'] != value['source'] + '.quarantined-' + value['id']
            or not isinstance(value['reason'], str) or not 1 <= len(value['reason']) <= 512
            or not _finite(value['created_at'])
            or (not _finite(value['closed_at']) if value['state'] == 'removed' else value['closed_at'] is not None)):
        raise WorkError('diagnostic ownership metadata is invalid or unsupported')
    pending = path.name == value['source'] + '.pending.json'
    active = path.name == f"{value['source']}-{value['id']}.json"
    closed = path.name == f"{value['source']}-{value['id']}.closed.json"
    if (not (pending or active or closed) or pending and value['state'] == 'removed'
            or active and value['state'] == 'moving' or closed and value['state'] != 'removed'):
        raise WorkError('diagnostic record name differs from its lifecycle phase')
    members = value['members']
    if not isinstance(members, list) or not 1 <= len(members) <= 3:
        raise WorkError('diagnostic file family is invalid')
    suffixes = []
    for item in members:
        if (not isinstance(item, dict) or set(item) != {'suffix', 'identity'} or item['suffix'] not in _SUFFIXES
                or not isinstance(item['identity'], list) or len(item['identity']) != 4
                or any(type(part) is not int or part < 0 for part in item['identity'])
                or not item['identity'][1]):
            raise WorkError('diagnostic member identity is invalid')
        suffixes.append(item['suffix'])
    if len(set(suffixes)) != len(suffixes) or '' not in suffixes:
        raise WorkError('diagnostic file family has no unique primary')
    return value


def _read_ownership(base: Path, path: Path) -> Diagnostic:
    if path.parent != record_directory(base):
        raise WorkError('diagnostic record is outside its index owner')
    raw = _read_bytes(path)
    try:
        value = _validate(base, path, json.loads(raw))
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise WorkError('diagnostic ownership metadata is invalid or unsupported') from exc
    return Diagnostic(path, value, hashlib.sha256(raw).hexdigest())


def read_record(base: Path, path: Path) -> Diagnostic:
    record = _read_ownership(base, path)
    observed = _read_replacement(base, record.value['replacement_epoch'])
    retention, _digest = _read_enrollment(base)
    return Diagnostic(path, record.value, record.digest, observed[0] if observed else None, retention)


def copied_diagnostic_changes(base: Path, copy) -> tuple:
    """Rebind verified copies without changing qualification or expiry evidence."""
    from daecore.tree_copy import CopiedPathChange

    directory = record_directory(base)
    if not file_probe.path_exists(directory):
        return ()
    changes = []
    # Relocation already copies and verifies the complete tree. Its ownership
    # census must be complete too; the short background inventory page is not
    # an authority to leave later records bound to the old physical files.
    with control_directory(directory, trusted=True):
        names = sorted(path.name for path in directory.iterdir())
    for name in names:
        if name in {_CURSOR_NAME, _ENROLLMENT_NAME, _REPLACEMENTS_NAME} or name.endswith('.closed.json'):
            continue
        record = read_record(base, directory / name)
        copy.copied_identity(record.path.relative_to(copy.source).as_posix())
        if record.value['state'] == 'removed':
            continue
        members = []
        for item in record.value['members']:
            expected = tuple(item['identity'])
            suffix = item['suffix']
            candidates = [Path(str(record.primary) + suffix)]
            if record.value['state'] == 'moving':
                candidates.append(base.parent / (record.value['source'] + suffix))
            original = next((path for path in candidates if file_identity(path) == expected), None)
            if original is None:
                raise WorkError('diagnostic source ownership changed before relocation')
            identity = copy.copied_identity(original.relative_to(copy.source).as_posix(), expected)
            members.append({**item, 'identity': list(identity)})
        value = {**record.value, 'members': members}
        raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
        changes.append(CopiedPathChange(record.path.relative_to(copy.source).as_posix(), contents=raw))
    return tuple(changes)


def records(base: Path, *, include_closed: bool = False, deadline: float | None = None, limit: int | None = None):
    """Bounded current records, including errors as retained observations."""
    directory = record_directory(base)
    limit = _MAX_RECORDS if limit is None else min(limit, _MAX_RECORDS)
    try:
        with control_directory(directory, trusted=True):
            deadline = time.monotonic() + 2.0 if deadline is None else deadline
            after = cleanup_cursor(base)
            incomplete = False

            def names():
                nonlocal incomplete
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if time.monotonic() >= deadline:
                            incomplete = True
                            return
                        if (entry.name not in {_CURSOR_NAME, _ENROLLMENT_NAME, _REPLACEMENTS_NAME}
                                and (include_closed or not entry.name.endswith('.closed.json'))):
                            yield entry.name

            # Bound retained names, not an arbitrary filesystem enumeration
            # prefix. Wrap once after the last inspected name.
            page = nsmallest(limit + 1, names(),
                             key=lambda name: (include_closed and name.endswith('.closed.json'), name <= after, name))
            incomplete |= len(page) > limit
            for name in page[:limit]:
                if time.monotonic() >= deadline:
                    incomplete = True
                    break
                path = directory / name
                if not re.fullmatch(re.escape(base.name) + r'\.gen-\d+(?:\.pending|-[0-9a-f]{32}(?:\.closed)?)\.json', name):
                    yield WorkResult(path, 'retained', 'index diagnostic metadata has no current ownership format')
                    continue
                try:
                    yield read_record(base, path)
                except (OSError, WorkError) as exc:
                    yield WorkResult(path, 'retained', f'index diagnostic ownership is unreadable: {exc}')
            if incomplete:
                yield WorkResult(directory, 'deferred', 'index diagnostic inventory budget reached')
    except FileNotFoundError:
        return
    except (OSError, WorkError) as exc:
        yield WorkResult(directory, 'retained', f'index diagnostic inventory is unreadable: {exc}')


def _save(base: Path, path: Path, value: dict, *, previous: Diagnostic | None = None) -> Diagnostic:
    value = _validate(base, path, value)
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    with control_directory(path.parent, create=True, trusted=True):
        if not publish_bytes(path, raw, overwrite=previous is not None,
                             replaces=previous.digest if previous is not None else None):
            raise WorkError('diagnostic identity already belongs to another record')
    return Diagnostic(path, value, hashlib.sha256(raw).hexdigest())


def cleanup_cursor(base: Path) -> str:
    path = record_directory(base) / _CURSOR_NAME
    try:
        with control_directory(path.parent, trusted=True):
            raw = read_bounded_regular(path, max_bytes=1024, root=path.parent)
    except FileNotFoundError:
        return ''
    try:
        value = json.loads(raw)
        if _other_version(value):
            return ''  # Cleanup starts over from the first record.
        if (not isinstance(value, dict) or set(value) != {'schema', 'after'}
                or type(value['schema']) is not int or not isinstance(value['after'], str)
                or Path(value['after']).name != value['after'] or not 1 <= len(value['after']) <= 255):
            raise ValueError('unsupported cleanup cursor')
    except (ValueError, TypeError, RecursionError) as exc:
        raise WorkError('index diagnostic cleanup progress is unreadable or unsupported') from exc
    return value['after']


def advance_inventory(base: Path, path: Path) -> None:
    """Persist record visitation, including retained or unreadable records."""
    cleanup_cursor(base)  # Refuse to overwrite a damaged control file.
    raw = json.dumps({'schema': SCHEMA, 'after': path.name}).encode('utf-8')
    with control_directory(record_directory(base), trusted=True):
        publish_bytes(record_directory(base) / _CURSOR_NAME, raw)


def _phase_name(record: Diagnostic, *, closed: bool = False) -> Path:
    suffix = '.closed.json' if closed else '.json'
    return record_directory(record.base) / f"{record.value['source']}-{record.value['id']}{suffix}"


def _publish_phase(record: Diagnostic, *, closed: bool = False) -> Diagnostic:
    from daecore._durable_file import durable_replace

    target = _phase_name(record, closed=closed)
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
    return _read_ownership(record.base, target)


def _resume(record: Diagnostic) -> Diagnostic:
    with control_directory(record.base.parent, trusted=True):
        return _publish_phase(_move_members(record) if record.value['state'] == 'moving' else record)


def _move_members(record: Diagnostic) -> Diagnostic:
    from contextlib import ExitStack

    from daecore._durable_file import durable_replace
    from daecore.storage.index.key import resolve_index_key
    from daecore.storage.index.pointer import catalog_paths
    from daecore.storage.index.shared_objects import SharedObjects

    source = record.base.parent / record.value['source']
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
    return _save(record.base, record.path, {**record.value, 'state': 'retained'}, previous=record)


def _pending_path(base: Path, source: Path) -> Path:
    return record_directory(base) / (source.name + '.pending.json')


def resume_source(base: Path, source: Path) -> tuple[Path, ...]:
    """Finish ownership of this candidate before a builder probes or reuses it."""
    try:
        record = _read_ownership(base, _pending_path(base, source))
    except FileNotFoundError:
        return ()
    complete = _resume(record)
    return tuple(path for path, _identity in complete.members)


def source_blocker(base: Path, source: Path) -> str | None:
    """Pending move ownership survives pointer changes and ordinary pruning."""
    try:
        _read_ownership(base, _pending_path(base, source))
    except FileNotFoundError:
        return None
    except (OSError, WorkError) as exc:
        return f'Diagnostic source ownership cannot be verified: {exc}'
    return 'An unfinished diagnostic move still owns this generation family.'


def quarantine(base: Path, source: Path, *, reason: str) -> tuple[Path, ...]:
    resumed = resume_source(base, source)
    if file_identity(source) is None:
        return resumed
    members = []
    for suffix in _SUFFIXES:
        identity = file_identity(Path(str(source) + suffix))
        if identity is not None:
            members.append({'suffix': suffix, 'identity': list(identity)})
    identity = uuid.uuid4().hex
    value = {
        'schema': SCHEMA, 'id': identity, 'base': base.name, 'source': source.name,
        'quarantine': source.name + '.quarantined-' + identity, 'reason': reason,
        'created_at': _clock()['wall'], 'members': members, 'state': 'moving',
        'replacement_epoch': _enroll(base), 'closed_at': None,
    }
    record = _save(base, _pending_path(base, source), value)
    complete = _resume(record)
    return (*resumed, *(path for path, _identity in complete.members))


def _clock_changed(previous: dict, sample: dict) -> bool:
    return (sample['wall'] < previous['wall'] or previous['process'] == sample['process']
            and abs((sample['wall'] - previous['wall']) - (sample['monotonic'] - previous['monotonic']))
            > _CLOCK_TOLERANCE_SECONDS)


_RETENTION_REASONS = {
    'moving': 'Quarantine is unfinished; its original members remain protected.',
    'removed': 'Only the compact failure record remains.',
    'unverified': 'No verified replacement publication is recorded; diagnostic data remains protected.',
    'clock_anomaly': 'A clock anomaly requires an extended diagnostic retention window.',
    'clock_missing': 'Diagnostic retention clock is unavailable; a protected window must be restarted.',
    'retaining': 'Keep diagnostic data for seven calendar days after verified replacement.',
    'eligible': None,
}
_NEXT_ACTIONS = {
    'moving': 'Retry the interrupted index rebuild; preserve these diagnostic files.',
    'unverified': 'Complete a verified index rebuild before diagnostic expiry can begin.',
    'clock_anomaly': 'Maintenance will extend the calendar deadline before cleanup.',
    'clock_missing': 'Maintenance will establish a fresh protected retention window.',
    'retaining': 'Maintenance will retry cleanup after the recorded calendar deadline.',
    'eligible': 'Maintenance rechecks ownership and active readers before removing this family.',
    'removed': 'Keep the compact failure evidence.',
}


def _retention_state(record: Diagnostic, *, now: float | None = None) -> str:
    if record.value['state'] == 'moving':
        return 'moving'
    if record.value['state'] == 'removed':
        return 'removed'
    replacement = record.replacement
    if replacement is None:
        return 'unverified'
    if record.clock is None:
        return 'clock_missing'
    sample = _clock()
    if now is not None:
        sample['wall'] = now
    if not _valid_clock(sample):
        return 'clock_missing'
    if _clock_changed(record.clock, sample):
        return 'clock_anomaly'
    if sample['wall'] < replacement['deadline']:
        return 'retaining'
    return 'eligible'


def retention_blocker(record: Diagnostic, *, now: float | None = None) -> str | None:
    return _RETENTION_REASONS[_retention_state(record, now=now)]


def eligible_members(record: Diagnostic, *, now: float | None = None):
    """Recheck the current receipt and every extant member without writing."""
    current = read_record(record.base, record.path)
    blocker = retention_blocker(current, now=now)
    if current.value['state'] != 'retained':
        return (), blocker
    members = _owned_members(current)
    return (members if blocker is None else ()), blocker


def _owned_members(record: Diagnostic):
    present = []
    expected_members = dict(record.members)
    for suffix in _SUFFIXES:
        path = Path(str(record.primary) + suffix)
        expected = expected_members.get(path)
        identity = file_identity(path)
        if identity is None:
            continue
        if identity != expected:
            raise WorkError(f'diagnostic member changed; preserve the whole family for review: {path}')
        present.append((path, expected[2]))
    return tuple(present)


def record_for_primary(base: Path, primary: Path) -> Diagnostic:
    if primary.parent != base.parent:
        raise WorkError('diagnostic family is outside its index owner')
    source, separator, identity = primary.name.rpartition('.quarantined-')
    if not separator or not re.fullmatch('[0-9a-f]{32}', identity):
        raise WorkError('diagnostic family has no current ownership record')
    record = None
    for name in (f'{source}-{identity}.json', f'{source}-{identity}.closed.json', f'{source}.pending.json'):
        try:
            record = read_record(base, record_directory(base) / name)
            break
        except FileNotFoundError:
            continue
    if record is None:
        raise WorkError('diagnostic family has no current ownership record')
    if record.primary != primary:
        raise WorkError('diagnostic ownership names another file family')
    return record


def finish_removal(record: Diagnostic) -> None:
    """Keep the compact original evidence after every heavy member is absent."""
    current = read_record(record.base, record.path)
    if current.value['state'] == 'removed':
        _publish_phase(current, closed=True)
        return
    if retention_blocker(current) is not None:
        raise WorkError('diagnostic retention changed before removal completion')
    members, blocker = eligible_members(current)
    if blocker is not None:
        raise WorkError(blocker)
    if members:
        return
    completed = _save(current.base, current.path,
                      {**current.value, 'state': 'removed', 'closed_at': _clock()['wall']}, previous=current)
    _publish_phase(completed, closed=True)


def mark_replacement(base: Path, *, generation: int, schema_version: int):
    """Persist one verified publication for every already-enrolled diagnostic.

    No census occurs at this commit boundary. Later failures enroll in a new
    batch, and repeated successful builds never replace the first proof.
    """
    path = record_directory(base)
    try:
        enrollment, _digest = _read_enrollment(base)
        if enrollment is None:
            return
        epoch = enrollment['epoch']
        if _read_replacement(base, epoch) is not None:
            return
        if _observe_clock(base) is None:
            raise WorkError('diagnostic enrollment disappeared before replacement publication')
        sample = _clock()
        evidence = {
            'schema': SCHEMA, 'epoch': epoch,
            'replacement': {'generation': generation, 'schema_version': schema_version,
                            'verified_at': sample['wall'], 'deadline': sample['wall'] + RETENTION_SECONDS},
            'clock': sample,
        }
        if not _valid_replacement(evidence['replacement'], sample):
            raise WorkError('the current clock cannot establish diagnostic retention')
        path = _replacement_path(base, epoch)
        with control_directory(path.parent, create=True, trusted=True):
            if not publish_bytes(path, json.dumps(evidence, allow_nan=False).encode('utf-8'), overwrite=False):
                raise WorkError('diagnostic verification receipt was already occupied')
    except (OSError, WorkError) as exc:
        yield WorkResult(path, 'retained', f'diagnostic replacement evidence was not saved: {exc}')


def _observe_clock(base: Path) -> bool | None:
    """Observe existing index-wide retention independently of record inventory."""
    current, digest = _read_enrollment(base)
    if current is None:
        return None
    sample = _clock()
    if not _valid_clock(sample):
        raise WorkError('the current clock cannot establish diagnostic retention')
    changed = _clock_changed(current['clock'], sample)
    minimum = max(current['minimum_until'], sample['wall'] + RETENTION_SECONDS) if changed else current['minimum_until']
    if not _valid_clock(sample) or not _finite(minimum):
        raise WorkError('the current clock cannot establish diagnostic retention')
    updated = {**current, 'clock': sample, 'minimum_until': minimum,
               'clock_extended': current['clock_extended'] or changed}
    path = record_directory(base) / _ENROLLMENT_NAME
    with control_directory(path.parent, trusted=True):
        if not publish_bytes(path, json.dumps(updated, allow_nan=False).encode('utf-8'), replaces=digest):
            raise WorkError('diagnostic retention changed before its clock observation')
    return changed


def maintenance_page(base: Path, *, deadline: float | None = None, limit: int | None = None):
    """One fair page for clock/move progress and the cleanup using that evidence.

    The caller holds the generation lease. Advance across unreadable and
    noneligible records too; action-only cursors cannot provide inventory fairness.
    """
    # An unreadable or budget-exhausted page cannot hide a clock anomaly that
    # would become undetectable after restart. Missing enrollment is different:
    # initialize it only after finding current ownership, never from file names.
    try:
        changed = _observe_clock(base)
    except (OSError, WorkError) as exc:
        yield WorkResult(record_directory(base), 'retained', f'index diagnostic retention remains protected: {exc}')
        return
    if changed:
        yield WorkResult(record_directory(base), 'retained', 'clock anomaly extended the index diagnostic retention window')
    clock_observed = changed is not None
    last = None
    try:
        for record in records(base, deadline=deadline, limit=limit):
            if record.path.parent == record_directory(base):
                last = record.path
            if isinstance(record, WorkResult):
                yield record
                continue
            try:
                if not clock_observed:
                    _enroll(base)
                    clock_observed = True
                record = read_record(base, record.path)
                if record.path.name.endswith('.pending.json'):
                    record = read_record(base, _resume(record).path)
                if record.value['state'] == 'removed':
                    finish_removal(record)
                    continue
                if record.replacement is not None and retention_blocker(record) is None:
                    finish_removal(record)
                    record = record_for_primary(base, record.primary)
                yield record
            except (OSError, WorkError) as exc:
                yield WorkResult(record.path, 'retained', f'index diagnostic evidence remains protected: {exc}')
    finally:
        if last is not None:
            advance_inventory(base, last)


def maintain(base: Path, *, deadline: float | None = None):
    """Retry owner progress without interpreting results as deletion authority."""
    for result in maintenance_page(base, deadline=deadline):
        if isinstance(result, WorkResult):
            yield result


def observe(base: Path, budget):
    """Project current diagnostic evidence without opening an index or writing."""
    from datetime import UTC, datetime

    from daecore.artifact_observation import ArtifactObservation, ArtifactVerification

    progress_blocker = None
    try:
        cleanup_cursor(base)
    except (OSError, WorkError) as exc:
        progress_blocker = f'Diagnostic cleanup progress requires local review: {exc}'
        budget.note(progress_blocker)
    for record in records(base, include_closed=True):
        budget.check()
        budget.remaining -= 1
        if isinstance(record, WorkResult):
            budget.note(f'{record.path}: {record.reason}')
            yield ArtifactObservation(
                path=str(record.path), owner='indexes', purpose='Failed index evidence',
                role='unknown_index_diagnostic', identity=str(record.path),
                compatibility_reason=record.reason, retention_reason='Diagnostic ownership cannot be established.',
                cleanup='protected', blockers=(record.reason,), next_action='Preserve for local review.',
            )
            continue
        value = record.value
        state = _retention_state(record)
        removed = value['state'] == 'removed'
        path = record.path if removed else record.primary
        attention = state not in {'retaining', 'removed', 'eligible'}
        next_action = _NEXT_ACTIONS[state]
        try:
            _members, blocker = eligible_members(record)
        except (OSError, WorkError) as exc:
            blocker = f'Diagnostic ownership changed or is unreadable: {exc}'
            attention = True
            next_action = 'Preserve this family for local review.'
        if progress_blocker and state == 'eligible':
            blocker, attention = progress_blocker, True
            next_action = 'Preserve unsupported cleanup progress for local review.'
        replacement = record.replacement
        deadline = datetime.fromtimestamp(replacement['deadline'], UTC).isoformat() if replacement else None
        reason = value['reason'] + (' Only the compact failure record remains.' if removed else
                                   ' Failed index bytes are retained for diagnosis.')
        if record.clock_extended:
            reason += ' Retention includes protection for a detected clock anomaly.'
        if replacement and not removed:
            reason += f' Calendar retention ends {deadline}.'
        yield ArtifactObservation(
            path=str(path), owner='indexes', purpose='Failed index evidence',
            role='index_failure_record' if removed else 'quarantined_index', identity=value['id'],
            version=str(SCHEMA), compatibility='supported',
            compatibility_reason='Current diagnostic ownership format; failed index bytes are not rollback data.',
            verification=ArtifactVerification.metadata(
                'Recorded file identities and verified replacement publication; index contents were not reopened.'
                if replacement else 'Recorded file identities; no verified replacement publication is recorded.'),
            retention_reason=reason, created_at=datetime.fromtimestamp(value['created_at'], UTC).isoformat(),
            eligible_after=deadline if not removed else None,
            cleanup='retained' if removed or blocker else 'eligible',
            blockers=(blocker,) if blocker and attention else (),
            next_action=next_action,
            members=() if removed else (*tuple(str(member) for member, _identity in record.members if member != path),
                                        str(record.path)),
        )
