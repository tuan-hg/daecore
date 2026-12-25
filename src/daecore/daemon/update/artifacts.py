"""Inspect completed update evidence and retire only artifacts whose use has ended."""
from __future__ import annotations

import contextlib
import json
import os
import re
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from daecore import file_probe
from daecore.artifact_observation import (
    ArtifactObservation,
    ArtifactVerification,
    ObservationBudget,
    ObservationLimit,
)
from daecore.daemon.update.protocol import PROTOCOL_VERSION
from daecore.daemon.update.protocol import REQUEST_KEYS as _REQUEST_KEYS
from daecore.daemon.update.protocol import digest as _sha
from daecore.daemon.update.protocol import write_record as _write
from daecore.digests import is_sha256

_COMPLETED_RESULTS_KEPT = 5
# The most one record of an update may hold, and the most one of the two pointer records beside the updates may.
_RECORD_BYTES = 131072
_POINTER_BYTES = 64
_RECEIPT_RECORDS = ('request.json', 'state.json', 'result.json', 'child-exit.json')
# Everything an update puts in its folder; anything else belongs to someone this collector cannot speak for.
_OWNED_MEMBERS = frozenset({*_RECEIPT_RECORDS, 'kit', 'preimage', '.preimage-stage'})
_RESULT_KEYS = frozenset({'id', 'request_sha256', 'status', 'detail', 'daemon_restarted', 'completed_order',
                          'phase_durations_ms', 'model_fingerprint', 'repair'})
_PURPOSE = 'Update recovery and diagnostic evidence'


def _is_update_id(name: str) -> bool:
    return re.fullmatch('[0-9a-f]{32}', name) is not None


def _is_linked(info) -> bool:
    """Whether a Windows entry is a link or junction (a reparse point); other systems report none."""
    return bool(getattr(info, 'st_file_attributes', 0) & 0x400)


def _is_plain_directory(info) -> bool:
    return stat.S_ISDIR(info.st_mode) and not _is_linked(info)


def _is_owned_record(info, max_bytes: int) -> bool:
    """Whether an entry is one regular file of bounded size, with no second name and no link."""
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not _is_linked(info)
            and info.st_size <= max_bytes)


def _is_completion_order(value) -> bool:
    return type(value) is int and 0 <= value < 2**63 - 1


def _in_this_format(request) -> bool:
    """Whether a request holds exactly this release's fields under this release's protocol number."""
    return (set(request) == _REQUEST_KEYS and type(request['schema']) is int
            and request['schema'] == PROTOCOL_VERSION)


def _update_directory_identity(home, directory):
    """Bind removal to this home's physical update record directory."""
    from daecore.operation_files.results import WorkError

    root = Path(home).resolve() / 'recovery' / 'updates'
    directory = Path(directory).absolute()
    if not _is_update_id(directory.name) or directory.parent.resolve() != root:
        raise WorkError('update cleanup target is outside its owning directory')
    identities = []
    for path in (root.parent, root, directory):
        info = path.lstat()
        if not _is_plain_directory(info):
            raise WorkError('update cleanup directory was replaced or linked')
        identities.append((info.st_dev, info.st_ino))
    return tuple(identities)


def _release_copy(home, directory, identity, path, deadline):
    """Remove one recovery copy of an update, unless it or its folder is no longer what was inspected."""
    from daecore.operation_files.results import WorkError, WorkResult
    from daecore.operation_files.work_area import WorkArea

    info = path.lstat()
    if not _is_plain_directory(info):
        raise WorkError('update predecessor cleanup target was replaced or linked')
    if time.monotonic() >= deadline:
        return WorkResult(path, 'deferred', 'update cleanup budget exhausted')
    area = WorkArea.for_publication(home, path)
    with area.allocate('update-preimage', reason='verified reopening released the predecessor copy',
                       cleanup_on_exit=False, timeout=0) as work:
        current = path.lstat()
        if (_update_directory_identity(home, directory) != identity
                or (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino)):
            raise WorkError('update predecessor changed before removal')
        path.rename(work.payload)
    return area.collect_released(work.path, seconds=deadline - time.monotonic())


def release_preimages(home, directory, *, deadline=None, names=('preimage', '.preimage-stage', 'kit')):
    from daecore._exclusive_lock import LockHeldError
    from daecore.operation_files.results import WorkError, WorkResult

    identity = _update_directory_identity(home, directory)
    deadline = time.monotonic() + 2.0 if deadline is None else deadline
    results = []
    for name in names:
        path = directory / name
        try:
            result = _release_copy(home, directory, identity, path, deadline)
        except FileNotFoundError:
            continue
        except LockHeldError as exc:
            result = WorkResult(path, 'deferred', str(exc))
        except (OSError, WorkError) as exc:
            result = WorkResult(path, 'failed', str(exc))
        results.append(result)
    return results


class _UnownedUpdateReceipt(RuntimeError):
    """A receipt contains files that this collector has no authority to remove."""


def _are_phase_durations(value) -> bool:
    return isinstance(value, dict) and all(
        isinstance(phase, str) and type(ms) in (int, float) for phase, ms in value.items())


@dataclass(frozen=True)
class _Receipt:
    """The three bound records of a historical update, independent of live binaries."""

    request: dict
    state: dict
    result: dict

    def validate_binding(self, home, directory, *, moved_from: str | None = None) -> None:
        digest = self.state.pop('state_sha256', None)
        if not (self._request_is_this_update(home, directory, moved_from) and self._result_answers_the_request(directory)
                and self._state_is_sealed(digest)):
            raise RuntimeError('update receipt does not match its request and state')

    def _request_is_this_update(self, home, directory, moved_from: str | None) -> bool:
        request = self.request
        return (_in_this_format(request) and request['id'] == directory.name
                and (request['home'] == str(home.resolve()) or moved_from is not None and request['home'] == moved_from))

    def _result_answers_the_request(self, directory) -> bool:
        return self.result.get('id') == directory.name and self._names_the_request(self.result)

    def _names_the_request(self, record) -> bool:
        return record.get('request_sha256') == _sha(self.request)

    def _state_is_sealed(self, digest) -> bool:
        state = self.state
        return type(state.get('schema')) is int and state['schema'] == PROTOCOL_VERSION and digest == _sha(state)

    @property
    def forward(self) -> bool:
        return (self.result.get('status') == 'committed'
                and self.state.get('data_verified') is True and self.state.get('decision') == 'forward')

    @property
    def terminal(self) -> bool:
        restored = (self.result.get('status') == 'failed-restored'
                    and self.state.get('rolled_back') is True and self.state.get('decision') == 'rollback')
        unstarted = (self.result.get('status') == 'failed'
                     and self.result.get('daemon_restarted') is False
                     and self.state == {'schema': PROTOCOL_VERSION, 'decision': 'forward'})
        return unstarted or self.state.get('decided') is True and (self.forward or restored)

    def validate_result(self) -> None:
        result = self.result
        if (set(result) - _RESULT_KEYS or not self._result_fields_are_typed()
                or not _are_phase_durations(result.get('phase_durations_ms', {}))
                or not is_sha256(str(result.get('model_fingerprint', '0' * 64)))):
            raise RuntimeError('update result has an invalid terminal format')

    def _result_fields_are_typed(self) -> bool:
        result = self.result
        return (isinstance(result.get('detail'), str) and type(result.get('daemon_restarted')) is bool
                and isinstance(result.get('repair', ''), str))

    def child_succeeded(self, child_exit) -> bool:
        shaped = isinstance(child_exit, dict) and set(child_exit) == {'id', 'request_sha256', 'returncode'}
        if not (shaped and child_exit['id'] == self.request['id'] and self._names_the_request(child_exit)
                and type(child_exit['returncode']) is int):
            raise RuntimeError('update child exit does not match its request')
        return child_exit['returncode'] == 0

    def validate_cleanup_notes(self) -> None:
        notes = self.state.get('cleanup_notes', [])
        if not isinstance(notes, list) or any(not isinstance(note, str) for note in notes):
            raise RuntimeError('update cleanup notes are invalid')

    def completed_order(self):
        order = self.result.get('completed_order')
        if order is not None and not _is_completion_order(order):
            raise RuntimeError('update completion order is invalid')
        return order

    def retention_reason(self, records, *, checkpoint_only) -> str | None:
        """Why this receipt must stay as evidence, or None when it records a finished update."""
        if not self.terminal:
            return 'failed or unfinished update evidence remains available'
        self.validate_result()
        if ('child-exit.json' in records and not self.child_succeeded(records['child-exit.json'])
                and self.forward and not checkpoint_only):
            return 'the update process did not exit successfully'
        self.validate_cleanup_notes()
        return None


def _written_in_another_format(directory, read_metadata=None) -> bool:
    """Whether this update's own request uses a request format other than this release's.

    Only the format decides: a request in this format whose records disagree stays evidence
    for its owner, and a request naming another directory proves nothing about this one.
    """
    path = directory / 'request.json'
    try:
        if read_metadata is None:
            if not _is_owned_record(path.lstat(), _RECORD_BYTES):
                return False
            raw = path.read_bytes()
        else:
            raw = read_metadata(path)
        request = json.loads(raw)
    except (OSError, ValueError):
        return False
    return isinstance(request, dict) and request.get('id') == directory.name and not _in_this_format(request)


@dataclass(frozen=True)
class _Completed:
    """One terminal receipt as inspected: its completion order, its folder, the identity of the files it was
    read from, and its result and request."""

    order: int | None
    directory: Path
    identity: tuple
    result: dict
    request: dict


def _read_records(directory, identity, read_metadata) -> dict:
    """The receipt's records by file name; the process-exit record only when the folder holds one."""
    names = ['request.json', 'state.json', 'result.json']
    if identity[-1] is not None:
        names.append('child-exit.json')
    records = {}
    for name in names:
        path = directory / name
        records[name] = json.loads(path.read_bytes() if read_metadata is None else read_metadata(path))
    return records


@dataclass
class _Inspection:
    """One pass over update receipts: where it reads, what it reads with, and where it reports."""

    home: Path
    observations: list
    checkpoint_only: bool = False
    read_metadata: Callable | None = None
    other_formats: list | None = None
    moved_from: str | None = None

    def completed(self, directory) -> _Completed | None:
        """Validate one terminal receipt for retention and measured update reads.

        A receipt in another request format goes to ``other_formats`` with no observation: this
        release can neither read nor recover it, so it holds nothing back.
        """
        from daecore.operation_files.results import WorkResult

        try:
            if _written_in_another_format(directory, self.read_metadata):
                if self.other_formats is not None:
                    self.other_formats.append(directory)
                return None
            return self._inspected(directory)
        except _UnownedUpdateReceipt as exc:
            self.observations.append(WorkResult(directory, 'retained', str(exc)))
        except FileNotFoundError:
            self.observations.append(WorkResult(directory, 'retained', 'update has no complete terminal receipt'))
        except (OSError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
            self.observations.append(WorkResult(directory, 'failed', str(exc)))
        return None

    def _inspected(self, directory) -> _Completed | None:
        from daecore.operation_files.results import WorkResult

        identity = _update_result_identity(self.home, directory, checkpoint_only=self.checkpoint_only)
        records = _read_records(directory, identity, self.read_metadata)
        receipt = _Receipt(records['request.json'], records['state.json'], records['result.json'])
        receipt.validate_binding(self.home, directory, moved_from=self.moved_from)
        reason = receipt.retention_reason(records, checkpoint_only=self.checkpoint_only)
        if reason is not None:
            self.observations.append(WorkResult(directory, 'retained', reason))
            return None
        if self.checkpoint_only:
            # A verified reopening releases recovery snapshots. Receipt
            # ordering and extra diagnostic files affect receipt deletion,
            # not whether this completed update still needs a checkpoint.
            order = 0
        else:
            # Missing ordering protects a receipt; file timestamps are not proof
            # of completion order and never provide an old-format adapter.
            order = receipt.completed_order()
            if order is None:
                self.observations.append(
                    WorkResult(directory, 'retained', 'completion order could not be established'))
        if _update_result_identity(self.home, directory, checkpoint_only=self.checkpoint_only) != identity:
            raise RuntimeError('update receipt changed during inspection')
        return _Completed(order, directory, identity, receipt.result, receipt.request)


@dataclass(frozen=True, slots=True)
class UpdateArtifactCensus:
    artifacts: tuple[ArtifactObservation, ...]
    runtime_roles: tuple[tuple[str, str], ...]


def _observation(directory, role, **facts) -> ArtifactObservation:
    return ArtifactObservation(path=str(directory.absolute()), owner='updates', purpose=_PURPOSE, role=role,
                               identity=directory.name, **facts)


def _superseded(directory) -> ArtifactObservation:
    return _observation(
        directory, 'superseded_update',
        compatibility_reason='Written in another update request format, which this release can neither '
                             'read nor recover.',
        retention_reason='No update is pending, so nothing can still need it.',
        cleanup='eligible', next_action='Routine cleanup retires it.',
    )


def _unfinished(directory, notes) -> ArtifactObservation:
    detail = '; '.join(item.reason for item in notes) or 'No verified terminal outcome is recorded.'
    return _observation(
        directory, 'unfinished_update',
        compatibility_reason='The update owner could not establish current terminal evidence.',
        retention_reason=detail[:4096], cleanup='protected', blockers=(detail[:4096],),
        next_action='Preserve until the update owner proves a terminal outcome.',
    )


@dataclass
class _Census:
    """One read of the update folders for the artifact census, and what each runtime folder they name was to
    them."""

    home: Path
    budget: ObservationBudget
    update_pending: bool
    roles: dict[str, set[str]] = field(default_factory=dict)

    def observe(self, directory) -> ArtifactObservation:
        """What one update's folder is now: superseded, unfinished, or a finished update of a named outcome."""
        notes, other_format = [], []
        # This owner checks bounded records, request/state/result bindings,
        # and physical identities. Its result proves recorded completion,
        # not that today's data still equals the old publication.
        self.budget.require_directory(directory)
        completed = _Inspection(
            self.home, notes, checkpoint_only=True, other_formats=other_format,
            read_metadata=lambda path: self.budget.read_bytes(path, max_bytes=_RECORD_BYTES),
        ).completed(directory)
        if other_format and not self.update_pending:
            return _superseded(directory)
        if completed is None:
            return _unfinished(directory, notes)
        return self._finished(completed)

    def _finished(self, completed: _Completed) -> ArtifactObservation:
        directory = completed.directory
        request = self.budget.read_json(directory / 'request.json', max_bytes=_RECORD_BYTES)
        result = completed.result
        if (_sha(request) != result['request_sha256']
                or _update_result_identity(self.home, directory, checkpoint_only=True) != completed.identity):
            raise RuntimeError('update receipt changed during observation')
        status = result['status']
        self._note_runtime_roles(request, status)
        return _observation(
            directory, {'committed': 'completed_update', 'failed-restored': 'restored_update',
                        'failed': 'failed_update'}[status],
            version=str(PROTOCOL_VERSION), compatibility='supported',
            compatibility_reason='Current update receipt protocol; not a historical data restore point.',
            verification=ArtifactVerification.metadata('Bound request, state, result and process-exit records.'),
            retention_reason=f'Recorded outcome: {status}. Receipt retention is distinct from heavy snapshot '
                             'release.',
            cleanup='retained',
            next_action='The update owner rechecks process use and snapshot release before cleanup.',
        )

    def _note_runtime_roles(self, request, status) -> None:
        """Record what each runtime folder this update names was to it: its candidate or its predecessor."""
        for key, role in (('candidate', 'failed_candidate' if status != 'committed' else 'retained_runtime'),
                          ('old_runtime', 'predecessor_runtime')):
            value = request.get(key)
            if isinstance(value, str) and Path(value).is_absolute() and Path(value).parent == self.home / 'runtime':
                self.roles.setdefault(value, set()).add(role)

    def runtime_roles(self) -> tuple[tuple[str, str], ...]:
        """Each named runtime folder with its one role; a folder that played several is a kept runtime."""
        return tuple((path, next(iter(values)) if len(values) == 1 else 'retained_runtime')
                     for path, values in sorted(self.roles.items()))


def observe_update_artifacts(home: Path, budget: ObservationBudget) -> UpdateArtifactCensus:
    """Read current receipt metadata without executing recovery or hashing code."""
    artifacts = []
    census = _Census(home, budget, file_probe.path_exists(home / 'runtime-update.json', follow_symlinks=False))
    for directory in budget.children(home / 'recovery' / 'updates'):
        if directory.name.startswith('.'):
            continue
        try:
            budget.check()
            artifacts.append(census.observe(directory))
        except ObservationLimit:
            break
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            budget.note(f'{directory}: {exc}')
    return UpdateArtifactCensus(tuple(artifacts), census.runtime_roles())


def _receipt_names(root, children, observations, deadline):
    """The update folders among CHILDREN, within this pass's count and time; what stops the pass early is noted."""
    from daecore.operation_files.results import WorkResult

    count = 0
    while True:
        try:
            child = next(children)
        except StopIteration:
            return
        except OSError as exc:
            observations.append(WorkResult(root, 'failed', str(exc)))
            return
        if count >= 4096 or time.monotonic() >= deadline:
            observations.append(WorkResult(root, 'deferred', 'update receipt inspection remains incomplete'))
            return
        if not _is_update_id(child.name):
            continue
        count += 1
        yield child.name


def _scan_updates(root):
    """The entries of the folder that holds the updates, once it and its parent are folders of their own."""
    for parent in (root.parent, root):
        if not _is_plain_directory(parent.lstat()):
            raise RuntimeError('update result storage was replaced or linked')
    return os.scandir(root)


def _completed_results(home, *, checkpoint_only=False, other_formats=None, moved_from=None):
    """Inspect only this protocol's bounded, verified terminal receipts."""
    from daecore.operation_files.results import WorkResult

    root = home / 'recovery' / 'updates'
    completed, observations = [], []
    try:
        children = _scan_updates(root)
    except FileNotFoundError:
        return completed, observations
    except (OSError, RuntimeError) as exc:
        return completed, [WorkResult(root, 'failed', str(exc))]
    inspection = _Inspection(home, observations, checkpoint_only=checkpoint_only,
                             other_formats=other_formats, moved_from=moved_from)
    deadline = time.monotonic() + 2.0
    with children:
        for name in _receipt_names(root, children, observations, deadline):
            item = inspection.completed(root / name)
            if item is not None:
                completed.append(item)
    newest_first = sorted(completed, reverse=True,
                          key=lambda item: (item.order if item.order is not None else -1, item.directory))
    return newest_first, observations


def _pointer_record(path):
    """The value of one of the two small records beside the updates; it must be a small file of its own."""
    if not _is_owned_record(path.lstat(), _POINTER_BYTES):
        raise ValueError(f'{path.name} was replaced or linked')
    return json.loads(path.read_bytes())


def _last_committed_result(home):
    """The newest successful update's verified receipt. A small record names
    it, so ordinary updates never scan every historical update directory. The
    receipt counts only while its completion order is still the newest one
    recorded, so a record a later success could not replace is never trusted."""
    root = home / 'recovery' / 'updates'
    try:
        update_id, newest = _pointer_record(root / '.last-committed'), _pointer_record(root / '.completed-order')
    except (OSError, ValueError):
        return None
    if not isinstance(update_id, str) or not _is_update_id(update_id):
        return None
    item = _Inspection(home, []).completed(root / update_id)
    if item is None or item.order != newest or item.result['status'] != 'committed':
        return None
    return item.result


def last_update_problem(home, *, settled_at: float | None = None, moved_from: str | None = None) -> dict | None:
    """How the newest finished update ended when it did not commit: its outcome, cause and fix.

    A later successful update is newer, so it clears this. So does a command that verified the serving
    runtime and succeeded after it (``settled_at``, epoch seconds), such as a setup that found nothing to
    change; a problem whose finish time cannot be read stays shown.
    """
    completed, observations = _completed_results(home, moved_from=moved_from)
    if any(item.path == home / 'recovery' / 'updates' for item in observations):
        return _unknown_result()
    if any(item.order is None for item in completed):
        return _unknown_result()
    # A reserved order can outlive its receipt, including after a crash. A gap shows
    # that the latest outcome is unknown, even if an older failure still reads cleanly.
    try:
        newest = _pointer_record(home / 'recovery' / 'updates' / '.completed-order')
    except FileNotFoundError:
        pass  # No reserved order. An empty or unfinished folder alone proves nothing.
    except (OSError, ValueError, RecursionError):
        return _unknown_result()
    else:
        if not _is_completion_order(newest) or not completed or completed[0].order != newest:
            return _unknown_result()
    if not completed or completed[0].result['status'] == 'committed':
        return None
    if settled_at is not None:
        try:
            if (completed[0].directory / 'result.json').stat().st_mtime < settled_at:
                return None
        except OSError:
            pass
    result = completed[0].result
    return {'status': result['status'], 'detail': result['detail'], 'repair': result.get('repair')}


def _unknown_result() -> dict:
    return {'status': 'unknown', 'detail': 'The latest update result could not be verified.',
            'repair': 'daecore doctor'}


def verified_model_fingerprint(home) -> str | None:
    """What the newest successful update's model check proved, when every
    model passed it. A newer check that did not pass, or an update that
    skipped its models, leaves no evidence to reuse."""
    return (_last_committed_result(home) or {}).get('model_fingerprint')


def update_read_measurement(home):
    """The newest successful update's own phase timings, kept in its receipt,
    so normal activity can never push them out of reach. Incomplete evidence
    stays offline."""
    from daecore.daemon.maintenance.events import measured_update_retry_seconds

    result = _last_committed_result(home)
    if result is None:
        return None
    events = [{'kind': 'update.phase_duration', 'update_id': result['id'], 'phase': phase, 'duration_ms': value}
              for phase, value in result.get('phase_durations_ms', {}).items()]
    return (events, result) if measured_update_retry_seconds(events, result) is not None else None


def _require_only_owned_members(directory) -> None:
    """Refuse a receipt folder that holds anything an update did not put there."""
    with os.scandir(directory) as files:
        for count, member in enumerate(files):
            if count >= 7 or member.name not in _OWNED_MEMBERS:
                raise _UnownedUpdateReceipt('update receipt contains unowned files; preserved for its owner')


def _record_identity(path, *, optional=False):
    """One record's file identity, or None for an optional record that is absent."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        if not optional:
            raise
        return None
    if not _is_owned_record(info, _RECORD_BYTES):
        raise RuntimeError('update receipt file is not a bounded owned record')
    return (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)


def _update_result_identity(home, directory, *, checkpoint_only=False):
    """Snapshot the exact records authorized by a terminal receipt inspection."""
    identities = [_update_directory_identity(home, directory)]
    if not checkpoint_only:
        _require_only_owned_members(directory)
    for name in _RECEIPT_RECORDS:
        identities.append(_record_identity(directory / name, optional=name == 'child-exit.json'))
    return tuple(identities)


def _order_from_receipts(home):
    """The highest completion order the receipts hold, or None when they could not all be read."""
    completed, observations = _completed_results(home)
    if any(item.status in {'failed', 'deferred'} for item in observations):
        return None
    return max((item.order for item in completed if item.order is not None), default=0)


def _highest_recorded_order(home, path):
    """The highest completion order given out so far: the small record's value or, before the first record is
    written, the highest the receipts hold. None when those receipts could not all be read."""
    from daecore.operation_files.results import WorkError

    try:
        info = path.lstat()
    except FileNotFoundError:
        return _order_from_receipts(home)
    if not _is_owned_record(info, _POINTER_BYTES):
        raise WorkError('update completion order was replaced or linked')
    previous = json.loads(path.read_bytes())
    if not _is_completion_order(previous):
        raise WorkError('update completion order is invalid')
    return previous


def next_completed_order(home, directory):
    """Reserve an order under the existing updater locks, allowing crash gaps.

    One small high-water record avoids scanning all past updates on every
    success. Bootstrap from older receipts only when the record is absent.
    Failure protects the new receipt from pruning and cannot revoke success.
    """
    from daecore.operation_files.results import WorkError

    try:
        identity = _update_directory_identity(home, directory)
        path = directory.parent / '.completed-order'
        previous = _highest_recorded_order(home, path)
        if previous is None:
            return None
        order = max(time.time_ns(), previous) + 1
        if _update_directory_identity(home, directory) != identity:
            raise WorkError('update directory changed during completion')
        _write(path, order)
        return order
    except (OSError, ValueError, RuntimeError):
        return None


def checkpoint_retention_blockers(home: Path):
    """Keep recovery snapshots while an update's release cannot be proved."""
    from daecore.operation_files.results import WorkResult

    try:
        (home / 'runtime-update.json').lstat()
    except FileNotFoundError:
        pass
    except OSError as exc:
        return (WorkResult(home, 'failed', f'update recovery ownership unreadable: {exc}'),)
    else:
        return (WorkResult(home, 'retained', 'update recovery still owns the checkpoint ring'),)
    _completed, observations = _completed_results(home, checkpoint_only=True)
    return tuple(observations)


@dataclass
class _RetentionRun:
    """One cleanup budget and the snapshot-release proofs receipt removal depends on."""

    home: Path
    results: list
    deadline: float
    released: set[Path] = field(default_factory=set)

    @property
    def root(self) -> Path:
        return self.home / 'recovery' / 'updates'

    def _out_of_time(self) -> bool:
        """Whether the budget is spent, noting once that the rest waits for the next run."""
        from daecore.operation_files.results import WorkResult

        if time.monotonic() < self.deadline:
            return False
        self.results.append(WorkResult(self.root, 'deferred', 'update cleanup budget exhausted'))
        return True

    @contextlib.contextmanager
    def _noting_refusals(self, directory):
        """Record a removal that could not happen: deferred behind a held lock, failed otherwise."""
        from daecore._exclusive_lock import LockHeldError
        from daecore.operation_files.results import WorkResult

        try:
            yield
        except LockHeldError as exc:
            self.results.append(WorkResult(directory, 'deferred', str(exc)))
        except (OSError, RuntimeError) as exc:
            self.results.append(WorkResult(directory, 'failed', str(exc)))

    def _retire(self, directory, *, reason, unchanged, changed) -> None:
        """Move one receipt folder out and collect it, refused with CHANGED unless UNCHANGED still holds once the
        work area is held."""
        from daecore.operation_files.results import WorkError
        from daecore.operation_files.work_area import WorkArea

        area = WorkArea.for_publication(self.home, directory)
        with area.allocate('update-result', reason=reason, reference=directory.name,
                           cleanup_on_exit=False, timeout=0) as work:
            if not unchanged():
                raise WorkError(changed)
            directory.rename(work.payload)
        self.results.append(area.collect_released(work.path, seconds=self.deadline - time.monotonic()))

    def release_snapshots(self, recoveries) -> None:
        from daecore._exclusive_lock import LockHeldError
        from daecore.operation_files.results import WorkError, WorkResult

        for item in recoveries:
            if self._out_of_time():
                break
            directory = item.directory
            try:
                if _update_result_identity(self.home, directory, checkpoint_only=True) != item.identity:
                    raise WorkError('update receipt changed after inspection')
                cleanup = release_preimages(self.home, directory, deadline=self.deadline)
                self.results.extend(cleanup)
                if all(result.status in {'removed', 'absent'} for result in cleanup):
                    self.released.add(directory)
            except (OSError, WorkError, LockHeldError) as exc:
                self.results.append(WorkResult(directory, 'deferred', str(exc)))

    def retire_other_formats(self, directories) -> None:
        """Retire receipts in another request format: nothing here can read or recover them."""
        for directory in directories:
            if self._out_of_time():
                break
            with self._noting_refusals(directory):
                identity = _update_directory_identity(self.home, directory)
                self._retire(
                    directory, changed='update receipt changed before removal',
                    reason='written in another update request format, which nothing here can read or recover',
                    unchanged=lambda directory=directory, identity=identity: (
                        _update_directory_identity(self.home, directory) == identity
                        and _written_in_another_format(directory)),
                )

    def retire_receipts(self, completed) -> None:
        from daecore.operation_files.results import WorkError

        for index, item in enumerate(completed):
            if self._out_of_time():
                break
            directory = item.directory
            with self._noting_refusals(directory):
                if _update_result_identity(self.home, directory) != item.identity:
                    raise WorkError('update receipt changed after inspection')
                if directory not in self.released or item.order is None or index < _COMPLETED_RESULTS_KEPT:
                    continue
                self._retire(
                    directory, reason='five newer terminal update receipts are retained',
                    changed='update receipt directory changed before removal',
                    unchanged=lambda directory=directory, item=item: (
                        _update_result_identity(self.home, directory) == item.identity),
                )


def collect_update_artifacts(home: Path):
    """Release completed recovery copies; keep five compact terminal receipts.

    Receipts in another request format go too, because no release here can read or recover
    them. Nothing goes while an update is pending: it may still need anything in its folder.
    """
    from daecore.daemon.update.ownership import update_lock_path
    from daecore.held_lock import acquire_held_lock
    from daecore.operation_files.results import WorkResult
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    home = Path(home).absolute()
    root = home / 'recovery' / 'updates'
    if not file_probe.path_exists(root, follow_symlinks=False):
        return ()
    with contextlib.ExitStack() as locks:
        for path in (update_lock_path(home), home / 'runtime-update.lock'):
            lock = acquire_held_lock(path, purpose='completed-update-cleanup')
            if lock is None:
                return (WorkResult(root, 'deferred', 'an updater or result reader is still active'),)
            locks.enter_context(lock)
        if file_probe.path_exists(home / 'runtime-update.json', follow_symlinks=False):
            return (WorkResult(root, 'retained', 'update recovery still references its evidence'),)
        other_formats = []
        recoveries, results = _completed_results(home, checkpoint_only=True, other_formats=other_formats)
        completed, receipt_notes = _completed_results(home)
        seen = {(item.path, item.status, item.reason) for item in results}
        results.extend(item for item in receipt_notes if (item.path, item.status, item.reason) not in seen)
        # Five later completed results in even a partial census suffice to
        # retire an older result. Excess inventory must not prevent progress.
        run = _RetentionRun(home, results, time.monotonic() + 2.0)
        run.release_snapshots(recoveries)
        run.retire_other_formats(other_formats)
        run.retire_receipts(completed)
        return tuple(results)
