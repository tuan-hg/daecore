"""Inspect completed update evidence and retire only artifacts whose use has ended."""
from __future__ import annotations

import contextlib
import json
import os
import re
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path

from daecore import file_probe
from daecore.artifact_observation import (
    ArtifactObservation,
    ArtifactVerification,
    ObservationBudget,
    ObservationLimit,
)
from daecore.daemon.update_protocol import PROTOCOL_VERSION
from daecore.daemon.update_protocol import REQUEST_KEYS as _REQUEST_KEYS
from daecore.daemon.update_protocol import digest as _sha
from daecore.daemon.update_protocol import write_record as _write
from daecore.digests import is_sha256

_COMPLETED_RESULTS_KEPT = 5


def _update_directory_identity(home, directory):
    """Bind removal to this home's physical update record directory."""
    from daecore.operation_files import WorkError

    root = Path(home).resolve() / 'recovery' / 'updates'
    directory = Path(directory).absolute()
    if (not re.fullmatch('[0-9a-f]{32}', directory.name)
            or directory.parent.resolve() != root):
        raise WorkError('update cleanup target is outside its owning directory')
    identities = []
    for path in (root.parent, root, directory):
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise WorkError('update cleanup directory was replaced or linked')
        identities.append((info.st_dev, info.st_ino))
    return tuple(identities)


def release_preimages(home, directory, *, deadline=None, names=('preimage', '.preimage-stage', 'kit')):
    from daecore._exclusive_lock import LockHeldError
    from daecore.operation_files import WorkArea, WorkError, WorkResult

    identity = _update_directory_identity(home, directory)
    deadline = time.monotonic() + 2.0 if deadline is None else deadline
    results = []
    for name in names:
        path = directory / name
        try:
            info = path.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise WorkError('update predecessor cleanup target was replaced or linked')
            if time.monotonic() >= deadline:
                results.append(WorkResult(path, 'deferred', 'update cleanup budget exhausted'))
                continue
            area = WorkArea.for_publication(home, path)
            with area.allocate('update-preimage', reason='verified reopening released the predecessor copy',
                               cleanup_on_exit=False, timeout=0) as work:
                current = path.lstat()
                if (_update_directory_identity(home, directory) != identity
                        or (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino)):
                    raise WorkError('update predecessor changed before removal')
                path.rename(work.payload)
            results.append(area.collect_released(work.path, seconds=deadline - time.monotonic()))
        except FileNotFoundError:
            continue
        except LockHeldError as exc:
            results.append(WorkResult(path, 'deferred', str(exc)))
        except (OSError, WorkError) as exc:
            results.append(WorkResult(path, 'failed', str(exc)))
    return results


class _UnownedUpdateReceipt(RuntimeError):
    """A receipt contains files that this collector has no authority to remove."""


@dataclass(frozen=True)
class _Receipt:
    """The three bound records of a historical update, independent of live binaries."""

    request: dict
    state: dict
    result: dict

    def validate_binding(self, home, directory) -> None:
        request, state, result = self.request, self.state, self.result
        digest = state.pop('state_sha256', None)
        if (set(request) != _REQUEST_KEYS or type(request['schema']) is not int or request['schema'] != PROTOCOL_VERSION
            or request['id'] != directory.name or request['home'] != str(home.resolve())
            or result.get('id') != directory.name or result.get('request_sha256') != _sha(request)
            or type(state.get('schema')) is not int or state['schema'] != PROTOCOL_VERSION or digest != _sha(state)):
            raise RuntimeError('update receipt does not match its request and state')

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
        durations = result.get('phase_durations_ms', {})
        if (set(result) - {'id', 'request_sha256', 'status', 'detail', 'daemon_restarted', 'completed_order',
                           'phase_durations_ms', 'model_fingerprint', 'repair'}
                or not isinstance(result.get('detail'), str) or type(result.get('daemon_restarted')) is not bool
                or 'repair' in result and not isinstance(result['repair'], str)
                or not isinstance(durations, dict)
                or any(not isinstance(phase, str) or type(ms) not in (int, float) for phase, ms in durations.items())
                or not is_sha256(str(result.get('model_fingerprint', '0' * 64)))):
            raise RuntimeError('update result has an invalid terminal format')

    def child_succeeded(self, child_exit) -> bool:
        if (not isinstance(child_exit, dict) or set(child_exit) != {'id', 'request_sha256', 'returncode'}
                or child_exit['id'] != self.request['id'] or child_exit['request_sha256'] != _sha(self.request)
                or type(child_exit['returncode']) is not int):
            raise RuntimeError('update child exit does not match its request')
        return child_exit['returncode'] == 0

    def validate_cleanup_notes(self) -> None:
        notes = self.state.get('cleanup_notes', [])
        if not isinstance(notes, list) or any(not isinstance(note, str) for note in notes):
            raise RuntimeError('update cleanup notes are invalid')

    def completed_order(self):
        order = self.result.get('completed_order')
        if order is not None and (type(order) is not int or not 0 <= order < 2**63 - 1):
            raise RuntimeError('update completion order is invalid')
        return order


def _written_in_another_format(directory, read_metadata=None) -> bool:
    """Whether this update's own request uses a request format other than this release's.

    Only the format decides: a request in this format whose records disagree stays evidence
    for its owner, and a request naming another directory proves nothing about this one.
    """
    path = directory / 'request.json'
    try:
        if read_metadata is None:
            info = path.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 131072):
                return False
            raw = path.read_bytes()
        else:
            raw = read_metadata(path)
        request = json.loads(raw)
    except (OSError, ValueError):
        return False
    return (isinstance(request, dict) and request.get('id') == directory.name
            and (set(request) != _REQUEST_KEYS or type(request.get('schema')) is not int
                 or request['schema'] != PROTOCOL_VERSION))


def _completed_result(home, directory, observations, *, checkpoint_only=False, read_metadata=None,
                      other_formats=None):
    """Validate one terminal receipt for retention and measured update reads.

    A receipt in another request format goes to ``other_formats`` with no observation: this
    release can neither read nor recover it, so it holds nothing back.
    """
    from daecore.operation_files import WorkResult

    try:
        if _written_in_another_format(directory, read_metadata):
            if other_formats is not None:
                other_formats.append(directory)
            return None
        identity = _update_result_identity(home, directory, checkpoint_only=checkpoint_only)
        records = {}
        record_names = ['request.json', 'state.json', 'result.json']
        if identity[-1] is not None:
            record_names.append('child-exit.json')
        for name in record_names:
            path = directory / name
            records[name] = json.loads(path.read_bytes() if read_metadata is None else read_metadata(path))
        receipt = _Receipt(records['request.json'], records['state.json'], records['result.json'])
        receipt.validate_binding(home, directory)
        if not receipt.terminal:
            observations.append(WorkResult(directory, 'retained', 'failed or unfinished update evidence remains available'))
            return None
        receipt.validate_result()
        if 'child-exit.json' in records:
            if not receipt.child_succeeded(records['child-exit.json']) and receipt.forward and not checkpoint_only:
                observations.append(WorkResult(directory, 'retained', 'the update process did not exit successfully'))
                return None
        receipt.validate_cleanup_notes()
        if checkpoint_only:
            # A verified reopening releases recovery snapshots. Receipt
            # ordering and extra diagnostic files affect receipt deletion,
            # not whether this completed update still needs a checkpoint.
            if _update_result_identity(home, directory, checkpoint_only=True) != identity:
                raise RuntimeError('update receipt changed during inspection')
            return 0, directory, identity, receipt.result, receipt.request
        # Missing ordering protects a receipt; file timestamps are not proof
        # of completion order and never provide an old-format adapter.
        order = receipt.completed_order()
        if order is None:
            observations.append(WorkResult(directory, 'retained', 'completion order could not be established'))
        if _update_result_identity(home, directory) != identity:
            raise RuntimeError('update receipt changed during inspection')
        return order, directory, identity, receipt.result, receipt.request
    except _UnownedUpdateReceipt as exc:
        observations.append(WorkResult(directory, 'retained', str(exc)))
    except FileNotFoundError:
        observations.append(WorkResult(directory, 'retained', 'update has no complete terminal receipt'))
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
        observations.append(WorkResult(directory, 'failed', str(exc)))


@dataclass(frozen=True, slots=True)
class UpdateArtifactCensus:
    artifacts: tuple[ArtifactObservation, ...]
    runtime_roles: tuple[tuple[str, str], ...]


def observe_update_artifacts(home: Path, budget: ObservationBudget) -> UpdateArtifactCensus:
    """Read current receipt metadata without executing recovery or hashing code."""
    artifacts = []
    roles: dict[str, set[str]] = {}
    update_pending = file_probe.path_exists(home / 'runtime-update.json', follow_symlinks=False)
    for directory in budget.children(home / 'recovery' / 'updates'):
        if directory.name.startswith('.'):
            continue
        try:
            budget.check()
            notes, other_format = [], []
            # This owner checks bounded records, request/state/result bindings,
            # and physical identities. Its result proves recorded completion,
            # not that today's data still equals the old publication.
            budget.require_directory(directory)
            completed = _completed_result(home, directory, notes, checkpoint_only=True,
                                          read_metadata=lambda path: budget.read_bytes(path, max_bytes=131072),
                                          other_formats=other_format)
            if other_format and not update_pending:
                artifacts.append(ArtifactObservation(
                    path=str(directory.absolute()), owner='updates', purpose='Update recovery and diagnostic evidence',
                    role='superseded_update', identity=directory.name,
                    compatibility_reason='Written in another update request format, which this release can neither '
                                         'read nor recover.',
                    retention_reason='No update is pending, so nothing can still need it.',
                    cleanup='eligible', next_action='Routine cleanup retires it.',
                ))
                continue
            if completed is None:
                detail = '; '.join(item.reason for item in notes) or 'No verified terminal outcome is recorded.'
                artifacts.append(ArtifactObservation(
                    path=str(directory.absolute()), owner='updates', purpose='Update recovery and diagnostic evidence',
                    role='unfinished_update', identity=directory.name,
                    compatibility_reason='The update owner could not establish current terminal evidence.',
                    retention_reason=detail[:4096], cleanup='protected', blockers=(detail[:4096],),
                    next_action='Preserve until the update owner proves a terminal outcome.',
                ))
                continue
            request = budget.read_json(directory / 'request.json', max_bytes=131072)
            result = completed[3]
            if (_sha(request) != result['request_sha256']
                    or _update_result_identity(home, directory, checkpoint_only=True) != completed[2]):
                raise RuntimeError('update receipt changed during observation')
            status = result['status']
            for key, role in (('candidate', 'failed_candidate' if status != 'committed' else 'retained_runtime'),
                              ('old_runtime', 'predecessor_runtime')):
                value = request.get(key)
                if isinstance(value, str) and Path(value).is_absolute() and Path(value).parent == home / 'runtime':
                    roles.setdefault(value, set()).add(role)
            artifacts.append(ArtifactObservation(
                path=str(directory.absolute()), owner='updates', purpose='Update recovery and diagnostic evidence',
                role={'committed': 'completed_update', 'failed-restored': 'restored_update',
                      'failed': 'failed_update'}[status], identity=directory.name,
                version=str(PROTOCOL_VERSION), compatibility='supported',
                compatibility_reason='Current update receipt protocol; not a historical data restore point.',
                verification=ArtifactVerification.metadata('Bound request, state, result and process-exit records.'),
                retention_reason=f'Recorded outcome: {status}. Receipt retention is distinct from heavy snapshot release.',
                cleanup='retained', next_action='The update owner rechecks process use and snapshot release before cleanup.',
            ))
        except ObservationLimit:
            break
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            budget.note(f'{directory}: {exc}')
    return UpdateArtifactCensus(tuple(artifacts), tuple(
        (path, next(iter(values)) if len(values) == 1 else 'retained_runtime')
        for path, values in sorted(roles.items())
    ))


def _completed_results(home, *, checkpoint_only=False, other_formats=None):
    """Inspect only this protocol's bounded, verified terminal receipts."""
    from daecore.operation_files import WorkResult

    root = home / 'recovery' / 'updates'
    completed, observations = [], []
    try:
        for parent in (root.parent, root):
            info = parent.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise RuntimeError('update result storage was replaced or linked')
        children = os.scandir(root)
    except FileNotFoundError:
        return completed, observations
    except (OSError, RuntimeError) as exc:
        return completed, [WorkResult(root, 'failed', str(exc))]
    deadline = time.monotonic() + 2.0
    count = 0
    with children:
        while True:
            try:
                child = next(children)
            except StopIteration:
                break
            except OSError as exc:
                observations.append(WorkResult(root, 'failed', str(exc)))
                break
            if count >= 4096 or time.monotonic() >= deadline:
                observations.append(WorkResult(root, 'deferred', 'update receipt inspection remains incomplete'))
                break
            if not re.fullmatch('[0-9a-f]{32}', child.name):
                continue
            count += 1
            directory = root / child.name
            item = _completed_result(home, directory, observations, checkpoint_only=checkpoint_only,
                                     other_formats=other_formats)
            if item is not None:
                completed.append(item)
    return sorted(completed, key=lambda item: (item[0] if item[0] is not None else -1, item[1]), reverse=True), observations


def _last_committed_result(home):
    """The newest successful update's verified receipt. A small record names
    it, so ordinary updates never scan every historical update directory. The
    receipt counts only while its completion order is still the newest one
    recorded, so a record a later success could not replace is never trusted."""
    root = home / 'recovery' / 'updates'

    def small_record(name):
        path = root / name
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 64):
            raise ValueError(f'{name} was replaced or linked')
        return json.loads(path.read_bytes())

    try:
        update_id, newest = small_record('.last-committed'), small_record('.completed-order')
    except (OSError, ValueError):
        return None
    if not isinstance(update_id, str) or not re.fullmatch('[0-9a-f]{32}', update_id):
        return None
    item = _completed_result(home, root / update_id, [])
    return item[3] if item is not None and item[0] == newest and item[3]['status'] == 'committed' else None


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


def _update_result_identity(home, directory, *, checkpoint_only=False):
    """Snapshot the exact records authorized by a terminal receipt inspection."""
    identities = [_update_directory_identity(home, directory)]
    if not checkpoint_only:
        with os.scandir(directory) as files:
            for count, member in enumerate(files):
                if count >= 7 or member.name not in {'request.json', 'state.json', 'result.json', 'child-exit.json', 'kit', 'preimage', '.preimage-stage'}:
                    raise _UnownedUpdateReceipt('update receipt contains unowned files; preserved for its owner')
    for name in ('request.json', 'state.json', 'result.json', 'child-exit.json'):
        try:
            info = (directory / name).lstat()
        except FileNotFoundError:
            if name != 'child-exit.json':
                raise
            identities.append(None)
            continue
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 131072):
            raise RuntimeError('update receipt file is not a bounded owned record')
        identities.append((info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size))
    return tuple(identities)


def next_completed_order(home, directory):
    """Reserve an order under the existing updater locks, allowing crash gaps.

    One small high-water record avoids scanning all past updates on every
    success. Bootstrap from older receipts only when the record is absent.
    Failure protects the new receipt from pruning and cannot revoke success.
    """
    from daecore.operation_files import WorkError

    try:
        identity = _update_directory_identity(home, directory)
        path = directory.parent / '.completed-order'
        try:
            info = path.lstat()
        except FileNotFoundError:
            completed, observations = _completed_results(home)
            if any(item.status in {'failed', 'deferred'} for item in observations):
                return None
            previous = max((item[0] for item in completed if item[0] is not None), default=0)
        else:
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 64):
                raise WorkError('update completion order was replaced or linked')
            previous = json.loads(path.read_bytes())
            if type(previous) is not int or not 0 <= previous < 2**63 - 1:
                raise WorkError('update completion order is invalid')
        order = max(time.time_ns(), previous) + 1
        if _update_directory_identity(home, directory) != identity:
            raise WorkError('update directory changed during completion')
        _write(path, order)
        return order
    except (OSError, ValueError, RuntimeError):
        return None


def checkpoint_retention_blockers(home: Path):
    """Keep recovery snapshots while an update's release cannot be proved."""
    from daecore.operation_files import WorkResult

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

    def release_snapshots(self, recoveries) -> None:
        from daecore._exclusive_lock import LockHeldError
        from daecore.operation_files import WorkError, WorkResult

        for _order, directory, identity, _result, _request in recoveries:
            if time.monotonic() >= self.deadline:
                self.results.append(WorkResult(self.root, 'deferred', 'update cleanup budget exhausted'))
                break
            try:
                if _update_result_identity(self.home, directory, checkpoint_only=True) != identity:
                    raise WorkError('update receipt changed after inspection')
                cleanup = release_preimages(self.home, directory, deadline=self.deadline)
                self.results.extend(cleanup)
                if all(item.status in {'removed', 'absent'} for item in cleanup):
                    self.released.add(directory)
            except (OSError, WorkError, LockHeldError) as exc:
                self.results.append(WorkResult(directory, 'deferred', str(exc)))

    def retire_other_formats(self, directories) -> None:
        """Retire receipts in another request format: nothing here can read or recover them."""
        from daecore._exclusive_lock import LockHeldError
        from daecore.operation_files import WorkArea, WorkError, WorkResult

        for directory in directories:
            if time.monotonic() >= self.deadline:
                self.results.append(WorkResult(self.root, 'deferred', 'update cleanup budget exhausted'))
                break
            try:
                identity = _update_directory_identity(self.home, directory)
                area = WorkArea.for_publication(self.home, directory)
                with area.allocate('update-result', reason='written in another update request format, which '
                                   'nothing here can read or recover', reference=directory.name,
                                   cleanup_on_exit=False, timeout=0) as work:
                    if (_update_directory_identity(self.home, directory) != identity
                            or not _written_in_another_format(directory)):
                        raise WorkError('update receipt changed before removal')
                    directory.rename(work.payload)
                self.results.append(area.collect_released(work.path, seconds=self.deadline - time.monotonic()))
            except LockHeldError as exc:
                self.results.append(WorkResult(directory, 'deferred', str(exc)))
            except (OSError, RuntimeError) as exc:
                self.results.append(WorkResult(directory, 'failed', str(exc)))

    def retire_receipts(self, completed) -> None:
        from daecore._exclusive_lock import LockHeldError
        from daecore.operation_files import WorkArea, WorkError, WorkResult

        for index, (order, directory, identity, _result, _request) in enumerate(completed):
            if time.monotonic() >= self.deadline:
                self.results.append(WorkResult(self.root, 'deferred', 'update cleanup budget exhausted'))
                break
            try:
                if _update_result_identity(self.home, directory) != identity:
                    raise WorkError('update receipt changed after inspection')
                if directory not in self.released:
                    continue
                if order is None or index < _COMPLETED_RESULTS_KEPT:
                    continue
                area = WorkArea.for_publication(self.home, directory)
                with area.allocate('update-result', reason='five newer terminal update receipts are retained',
                                   reference=directory.name, cleanup_on_exit=False, timeout=0) as work:
                    if _update_result_identity(self.home, directory) != identity:
                        raise WorkError('update receipt directory changed before removal')
                    directory.rename(work.payload)
                self.results.append(area.collect_released(work.path, seconds=self.deadline - time.monotonic()))
            except LockHeldError as exc:
                self.results.append(WorkResult(directory, 'deferred', str(exc)))
            except (OSError, RuntimeError) as exc:
                self.results.append(WorkResult(directory, 'failed', str(exc)))


def collect_update_artifacts(home: Path):
    """Release completed recovery copies; keep five compact terminal receipts.

    Receipts in another request format go too, because no release here can read or recover
    them. Nothing goes while an update is pending: it may still need anything in its folder.
    """
    from daecore.daemon.update_ownership import update_lock_path
    from daecore.held_lock import acquire_held_lock
    from daecore.operation_files import WorkResult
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
