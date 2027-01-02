"""Reserve, track and settle one daemon start across process handoffs."""
from __future__ import annotations

import contextlib
import errno
import json
import os
import time
import uuid
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore.relay_support import (
    diagnostics,
    environment,
    home_location,
    identity,
    processes,
    protocol,
    spawn_process,
    spawn_records,
    startup_files,
)

SPAWN_OUTCOME_ENV = 'DAECORE_SPAWN_OUTCOME'
_CHILD_HANDOFFS = (SPAWN_OUTCOME_ENV, 'DAECORE_SERVE_HANDOFF', 'DAECORE_INSTALL_TRANSACTION_ID', 'DAECORE_SEED_VENV')


def _read_spawn_progress(payload, pending_path, reason):
    attempt = _recorded_attempt(payload, pending_path)
    if attempt is None:
        return None, None, {}, payload.get('recovery_reason') or reason or 'its start record is incomplete'
    try:
        state = attempt._read()
    except (OSError, ValueError, KeyError, TypeError):
        return attempt, None, _salvaged_state(attempt.state_path), 'its progress record is missing or unreadable'
    return attempt, state, state, reason


def _recorded_attempt(payload, pending_path: Path) -> DaemonSpawnAttempt | None:
    """The attempt a reservation names, or None when its path is not that attempt's own."""
    value = payload.get('path')
    if not isinstance(value, str) or not Path(value).is_absolute():
        return None
    if Path(value).name != f".daemon-outcome-{payload['attempt']}.json":
        return None
    return DaemonSpawnAttempt.recorded(Path(value), payload['attempt'], pending_path)


def _salvaged_state(path: Path) -> dict:
    """What a progress record that failed its checks still says."""
    try:
        raw = json.loads(path.read_text(encoding='utf-8')) if path.stat().st_size <= 16384 else {}
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _spawn_recovery_snapshot(home: Path):
    """Read independently durable ownership and time even if child state is lost."""
    path = spawn_records.pending_spawn_path(home)
    try:
        stamp = path.stat().st_mtime
    except FileNotFoundError:
        return None
    damaged = False
    reason = None
    try:
        payload = spawn_records.read_spawn_pending(path)
    except (OSError, ValueError):
        # The repaired record keeps the file's last write time, because looking at
        # it or cancelling it must not restart the recovery allowance.
        payload = {'attempt': uuid.uuid4().hex}
        damaged = True
        reason = 'its start record is unreadable'
    attempt, state, raw_state, reason = _read_spawn_progress(payload, path, reason)
    owner = payload.get('owner', raw_state.get('owner'))
    damaged = spawn_records.repair_spawn_timing(payload, stamp) or damaged
    if 'owner' not in payload:
        payload['owner'] = owner
        damaged = True
    if damaged and reason:
        payload['recovery_reason'] = reason
    remaining = max(0.0, payload['written_at'] + payload['startup_allowance_sec'] - time.time())
    children = spawn_records.recovery_spawn_children(raw_state, payload['attempt'])
    owner_status = 'gone' if payload.get('left') is True else spawn_process._spawn_record_status(owner)
    child_statuses = [spawn_process._spawn_record_status(child) for child in children]
    reason = spawn_records.spawn_recovery_reason(state, child_statuses, owner_status, reason)
    return {
        'path': path, 'payload': payload, 'attempt': attempt, 'state': state,
        'owner': owner_status, 'children': children, 'child_statuses': child_statuses,
        'remaining': remaining, 'reason': reason, 'damaged': damaged,
    }


def pending_spawn_active(home: Path) -> bool:
    """Observe a live, unsettled start, changing nothing. Only a running process proves one, never the record alone."""
    snapshot = _spawn_recovery_snapshot(home)
    if snapshot is None or _ended(snapshot):
        return False
    return snapshot['owner'] == 'live' or 'live' in snapshot['child_statuses']


def _ended(snapshot) -> bool:
    """Whether somebody settled this start or called it off."""
    state = snapshot['state'] or {}
    return bool(state.get('settled') or state.get('cancelled') or snapshot['payload'].get('cancelled'))


def unattended_start_runs(home: Path, port: int) -> bool:
    """Whether a start that lost its starter may still give this home a service on this port."""
    try:
        snapshot = _spawn_recovery_snapshot(home)
        return snapshot is not None and _joinable(snapshot, home, port)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _joinable(snapshot, home: Path, port: int) -> bool:
    if _unattended_time_left(snapshot) <= 0:
        return False
    usable = snapshot['payload'].get('port') == port and snapshot['attempt'].path.parent.parent == home
    return usable and not _published(snapshot)


def _unattended_time_left(snapshot) -> float:
    """Return how many seconds a start has left after the process that began it stopped waiting or died."""
    if snapshot['owner'] != 'gone' or 'live' not in snapshot['child_statuses']:
        return 0.0
    if snapshot['state'] is None or _ended(snapshot):
        return 0.0
    payload = snapshot['payload']
    given = payload.get('ready_within_sec')
    if type(given) not in (int, float) or not 0 < given <= payload['startup_allowance_sec']:
        # An older version began this start, or its record is damaged.
        return 0.0
    return max(0.0, payload['written_at'] + given - time.time())


def _published(snapshot) -> bool:
    """Whether the pidfile names a process of this start as the running service."""
    children = spawn_process._spawn_child_tree(snapshot['children'])
    return spawn_process._spawn_children_protection(snapshot['attempt'].path.parent.parent, children) is True


def pending_spawn_message(home: Path) -> str | None:
    """One actionable line for both native relays and package-backed callers."""
    import math

    try:
        snapshot = _spawn_recovery_snapshot(home)
    except OSError:
        return (f'daecore: the record of an earlier Daecore start cannot be read '
                f'({spawn_records.pending_spawn_path(home)}), so how long to wait is unknown.')
    if snapshot is None:
        return None
    reason = snapshot['reason'] or 'it has not finished'
    if snapshot['owner'] == 'live':
        reason = 'the process that began it is still running'
    elif 'live' in snapshot['child_statuses']:
        reason = 'a process it launched is still running'
    left = _unattended_time_left(snapshot)
    wait = f'up to {math.ceil(left)}' if left else f"at least {math.ceil(snapshot['remaining'])}"
    return (f'daecore: an earlier Daecore start is still in progress ({reason}); a new start '
            f"waits {wait}s more. Its record: {snapshot['path']}.")


def _settle_recovery_children(publication_home, snapshot) -> bool:
    """Settle proven children under the dispatch and pidfile publication locks."""
    children = spawn_process._spawn_child_tree(snapshot['children'])
    statuses = [spawn_process._spawn_record_status(child) for child in children]
    protection = spawn_process._spawn_children_protection(publication_home, children)
    if protection is None and 'live' in statuses:
        # The running process may be the published service.
        return False
    if protection is False:
        for child, status in zip(children, statuses, strict=True):
            if status == 'live' and not spawn_process._stop_spawn_process(child, home=publication_home):
                return False
    return True


def _retire_spawn_recovery(home, path, attempt, snapshot) -> bool:
    """Retire an expired reservation once its remaining processes are accounted for."""
    # The election covers the removal and its log line, so no later start announces the same record again.
    path.unlink()
    log_home = attempt.path.parent.parent if attempt is not None else home
    message = (f"daecore: cleared the record of an abandoned Daecore start after "
               f"{snapshot['payload']['startup_allowance_sec']:g}s "
               f"({snapshot['reason'] or 'no running process could be shown to own it'}): {path}")
    try:
        with startup_files.boot_log_path(log_home).open('ab') as stream:
            stream.write((message + '\n').encode('utf-8'))
    except OSError:
        diagnostics.stderr_note(message, bounded=True)
    if attempt is not None:
        for artifact in (attempt.path, attempt.state_path):
            try:
                artifact.unlink(missing_ok=True)
            except OSError:
                pass
    return True


def _settle_expired_spawn(home, path, attempt) -> bool:
    directories, publication_home = [home / 'relay'], home
    if attempt is not None:
        directories.append(attempt.path.parent)
        publication_home = attempt.path.parent.parent
    with _settlement_locks(directories, publication_home):
        snapshot = _spawn_recovery_snapshot(home)
        if snapshot is None:
            return True
        if _holds_others_back(snapshot) or not _settle_recovery_children(publication_home, snapshot):
            return False
        return _retire_spawn_recovery(home, path, attempt, snapshot)


@contextlib.contextmanager
def _settlement_locks(directories, publication_home):
    """Hold each dispatch lock once by its file identity, then the publication lock.

    A broker that outlives its requester holds the dispatch lock while it can still create a child.
    """
    with contextlib.ExitStack() as held:
        locked = []
        for directory in directories:
            if file_probe.path_exists(directory) and not any(os.path.samefile(directory, other) for other in locked):
                held.enter_context(DaemonSpawnAttempt._locked(directory))
                locked.append(directory)
        held.enter_context(spawn_process.pidfile_publication_lock(identity.pidfile_path(publication_home)))
        yield


def settle_pending_spawn(home: Path, *, join_port: int | None = None) -> bool:
    """Settle the previous start while holding spawn.lock: whether a new one may begin.

    A start whose starter lives holds the others back. Without its starter, a running one for ``join_port`` keeps the
    time it was given, so that a client that gave up and connects again joins it. Any other ends. If its evidence is
    lost, it holds the others back for a bounded time: the service's own leases still let only one serve.
    """
    path = spawn_records.pending_spawn_path(home)
    try:
        return _settle_recorded_spawn(home, path, join_port)
    except FileNotFoundError:
        return not file_probe.path_exists(path)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _settle_recorded_spawn(home, path, join_port) -> bool:
    snapshot = _spawn_recovery_snapshot(home)
    if snapshot is None:
        return True
    attempt = snapshot['attempt']
    if snapshot['damaged']:
        spawn_records.write_spawn_pending(path, snapshot['payload'])
    if join_port is not None and _joinable(snapshot, home, join_port):
        return False
    if _abandoned(snapshot) and _accounts_for_children(snapshot) and attempt.finish():
        return True
    snapshot = _spawn_recovery_snapshot(home)
    if snapshot is None:
        return True
    return not _holds_others_back(snapshot) and _settle_expired_spawn(home, path, attempt)


def _abandoned(snapshot) -> bool:
    return snapshot['owner'] == 'gone' or _ended(snapshot)


def _accounts_for_children(snapshot) -> bool:
    """Whether the record names every process this start created, so that settling it misses none."""
    state = snapshot['state']
    if not state:
        return False
    interrupted = state.get('launching') or state.get('settling')
    return not interrupted or 'live' in snapshot['child_statuses']


def _holds_others_back(snapshot) -> bool:
    return snapshot['owner'] == 'live' or snapshot['remaining'] > 0


class DaemonSpawnAttempt:
    """One private result channel plus a direct or brokered child monitor."""

    def __init__(self, env: dict[str, str], *, handoff: bool = False) -> None:
        directory = home_location.daecore_home() / 'relay'
        directory.mkdir(parents=True, exist_ok=True)
        self.identity = uuid.uuid4().hex
        self.path = directory / f'.daemon-outcome-{self.identity}.json'
        self.process = None
        self.pending_path = None
        with self._locked(directory):
            spawn_records.sweep_spawn_artifacts(directory)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump({'schema': spawn_records.SPAWN_OUTCOME_SCHEMA_VERSION, 'attempt': self.identity,
                           'outcome': 'handed-off' if handoff else 'pending',
                           **({'pid': os.getpid()} if handoff else {})}, stream)
            self._write({
                'schema': spawn_records.SPAWN_OUTCOME_SCHEMA_VERSION, 'attempt': self.identity,
                'owner': {'pid': os.getpid(), 'start': processes.process_start_token(os.getpid())},
                'children': [],
            })
        env[SPAWN_OUTCOME_ENV] = str(self.path)

    @classmethod
    def recorded(cls, path: Path, attempt_id: str, pending_path: Path | None = None) -> DaemonSpawnAttempt:
        """An attempt that another process began."""
        attempt = cls.__new__(cls)
        attempt.path, attempt.identity, attempt.pending_path = path, attempt_id, pending_path
        attempt.process = None
        return attempt

    @property
    def state_path(self) -> Path:
        # Older managed runtimes publish schema-1 outcomes by replacing the
        # entire result. Their admission receipt must not erase child custody.
        return self.path.with_name(f'.daemon-start-{self.identity}.json')

    def reserve(self, *, port: int | None = None, ready_within_sec: float | None = None) -> None:
        """Show the others this start, the port of its service and how long its starter waits for it."""
        path = spawn_records.pending_spawn_path(home_location.daecore_home())
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked(self.path.parent):
            state = self._read()
            with path.open('x', encoding='utf-8') as stream:
                json.dump({
                    'attempt': self.identity, 'path': str(self.path), 'owner': state['owner'],
                    'written_at': time.time(), 'port': port, 'ready_within_sec': ready_within_sec,
                    'startup_allowance_sec': max(spawn_records.SPAWN_RECOVERY_WAIT_SEC, ready_within_sec or 0.0),
                }, stream)
                stream.flush()
                os.fsync(stream.fileno())
            self.pending_path = path
            state['reserved'] = True
            self._write(state)

    def _read(self) -> dict:
        if self.state_path.stat().st_size > 16384:
            raise ValueError('oversized spawn reservation')
        payload = json.loads(self.state_path.read_text(encoding='utf-8'))
        return spawn_records.validate_spawn_state(payload, self.identity, self.path)

    def _write(self, payload: dict) -> None:
        # Callers hold the result lock; a partial write fails closed on recovery.
        with self.state_path.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())

    def _holds_reservation(self) -> bool:
        return (self.pending_path is not None and file_probe.path_exists(self.pending_path)
                and spawn_records.read_spawn_pending(self.pending_path).get('attempt') == self.identity)

    def _release_pending(self) -> None:
        if self._holds_reservation():
            self.pending_path.unlink(missing_ok=True)

    def _remove_records(self) -> None:
        self._release_pending()
        self.path.unlink(missing_ok=True)
        self.state_path.unlink(missing_ok=True)

    def finish(self) -> bool:
        """Cancel dispatch, settle children, then retire the attempt's authority."""
        try:
            if not file_probe.path_exists(self.state_path):
                return not self._holds_reservation()
            if not self._cancel_pending():
                return False
            with self._locked(self.path.parent), spawn_process.pidfile_publication_lock(identity.pidfile_path(self.path.parent.parent)):
                state = self._read()
                if state.get('settled'):
                    self._remove_records()
                    return True
                if not self._settle_children(state):
                    return False
                state['settled'] = True
                self._write(state)
                self._remove_records()
            poll = getattr(self.process, 'poll', None)
            if callable(poll):
                poll()  # Reap a directly owned POSIX child.
            return True
        except (OSError, ValueError, KeyError, TypeError):
            # The next elected spawner retries settlement or bounded recovery.
            return False

    def leave(self) -> bool:
        """Stop waiting, but let the service keep starting, so that the next connection can wait for it.

        Returns false if the start has used up its time.
        """
        try:
            pending = spawn_records.read_spawn_pending(self.pending_path)
            if (pending['attempt'] != self.identity or pending.get('cancelled')
                    or time.time() >= pending['written_at'] + pending['ready_within_sec']):
                return False
            # This process may keep running. Without the mark, other connections would wait for it instead of the service.
            spawn_records.write_spawn_pending(self.pending_path, {**pending, 'left': True})
            return True
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def _cancel_pending(self) -> bool:
        if self.pending_path is None:
            return True
        # Cancellation must remain visible even when a paused broker
        # holds the result lock longer than this waiter's lock budget.
        pending = spawn_records.read_spawn_pending(self.pending_path)
        if pending.get('attempt') != self.identity:
            return False
        spawn_records.write_spawn_pending(self.pending_path, {**pending, 'cancelled': True})
        return True

    def _settle_children(self, state: dict) -> bool:
        state['cancelled'] = True
        children = state['children'] = spawn_process._spawn_child_tree(state.get('children', []))
        self._write(state)
        protection = spawn_process._spawn_children_protection(self.path.parent.parent, children)
        if protection is None:
            return False
        return bool(protection) or self._stop_children(state)

    def _stop_children(self, state: dict) -> bool:
        children = state['children']
        interrupted = bool(state.get('settling'))
        state['settling'] = True
        self._write(state)

        def remember_children(found):
            for child in found:
                if child not in children:
                    children.append(child)
            self._write(state)

        log = startup_files.boot_log_path(self.path.parent.parent)
        try:
            with log.open('ab') as stream:
                stream.write(b'daecore: Daecore failed to start or timed out; stopping the processes this start launched\n')
        except OSError:
            pass
        settled = [
            spawn_process._stop_spawn_process(child, self.process, remember_children, home=self.path.parent.parent)
            for child in list(children)
        ]
        state['settling'] = interrupted
        self._write(state)
        return not interrupted and not state.get('launching') and all(settled)

    @staticmethod
    @contextlib.contextmanager
    def _locked(directory: Path):
        # Publication replaces the result file, so the lock needs a file of its own.
        # It is not spawn.lock, which the waiting spawner holds.
        fd = os.open(
            directory / '.daemon-outcomes.lock',
            os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600,
        )
        try:
            deadline = time.monotonic() + 1.0
            while True:
                try:
                    if os.name == 'nt':
                        import msvcrt

                        os.lseek(fd, 0xFFFFFFFE, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if (
                        exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}
                        or time.monotonic() >= deadline
                    ):
                        raise
                    time.sleep(0.01)
            yield
        finally:
            os.close(fd)


    @property
    def pid(self):
        return getattr(self.process, 'pid', None)

    def poll(self):
        return self.process.poll() if self.process is not None else None

    def outcome(self) -> str | None:
        try:
            # Windows readers do not share deletion: an unlocked read can
            # reject the publisher's rename and lose the only child result.
            with self._locked(self.path.parent):
                if self.path.stat().st_size > 4096:
                    return None
                payload = json.loads(self.path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        return spawn_records.decode_spawn_outcome(payload, self.identity)

    def close(self) -> None:
        if self.pending_path is not None:
            finish_spawn_attempt(self)
            return
        try:
            with self._locked(self.path.parent):
                self.path.unlink(missing_ok=True)
                self.state_path.unlink(missing_ok=True)
                self._release_pending()
        except (OSError, ValueError):
            # Leave cleanup to the bounded sweep if serialization is
            # unavailable; never unlink underneath an active publisher.
            pass


def _channel_attempt(value: str, home: Path) -> DaemonSpawnAttempt:
    path = Path(value)
    attempt = DaemonSpawnAttempt.recorded(path, path.stem.removeprefix('.daemon-outcome-'))
    if not _is_channel_path(attempt, home) or not all(map(file_probe.path_is_file, (
            path, attempt.state_path, path.parent / '.daemon-outcomes.lock'))):
        raise ValueError('invalid daemon spawn channel')
    return attempt


def _is_channel_path(attempt, home: Path) -> bool:
    path = attempt.path
    if not path.is_absolute() or path.parent.resolve() != (home / 'relay').resolve():
        return False
    return protocol.is_lower_hex(attempt.identity, 32) and path.name == f'.daemon-outcome-{attempt.identity}.json'


def _live_spawn_state(attempt, *, reservation_path=None, receiver=False):
    state = attempt._read()
    ended = state.get('cancelled') or state.get('settled')
    if ended or spawn_process._spawn_record_status(state.get('owner')) != 'live':
        raise ValueError('daemon spawn owner is no longer live')
    if state.get('reserved'):
        _require_reservation(attempt, state['owner'], reservation_path)
    if receiver:
        _require_receiver(state['children'])
    return state


def _require_reservation(attempt, owner, reservation_path) -> None:
    pending = spawn_records.read_spawn_pending(reservation_path or spawn_records.pending_spawn_path(attempt.path.parent.parent))
    expected = {'attempt': attempt.identity, 'path': str(attempt.path), 'owner': owner}
    if pending.get('cancelled') or any(pending.get(key) != value for key, value in expected.items()):
        raise ValueError('daemon spawn reservation was released')


def _require_receiver(children) -> None:
    current = {'pid': os.getpid(), 'start': processes.process_start_token(os.getpid())}
    if not current['start'] or current not in spawn_process._spawn_child_tree(children):
        raise ValueError('process is not a child of this daemon spawn')


def relinquish_spawn_outcome() -> None:
    """End this process's publication ownership after bind or handoff."""
    environment.handoff_value(SPAWN_OUTCOME_ENV, consume=True)


def spawn_outcome_channel() -> str | None:
    """The current child's live, home-bound channel, or no handoff authority."""
    value = environment.handoff_value(SPAWN_OUTCOME_ENV)
    if not value:
        return None
    try:
        attempt = _channel_attempt(value, home_location.daecore_home())
        # Child creation holds this lock until its identity is recorded.
        with attempt._locked(attempt.path.parent):
            _live_spawn_state(attempt, receiver=True)
        return value
    except (OSError, ValueError, TypeError, KeyError, RecursionError, RuntimeError):
        return None


def serve_handoff_received() -> bool:
    """A loop marker applies only to the successor in a real tracked handoff."""
    if environment.handoff_value('DAECORE_SERVE_HANDOFF') != '1':
        return False
    if (value := spawn_outcome_channel()) is None:
        return False
    try:
        attempt = _channel_attempt(value, home_location.daecore_home())
        with attempt._locked(attempt.path.parent):
            state = _live_spawn_state(attempt, receiver=True)
            result = json.loads(attempt.path.read_text(encoding='utf-8'))
            return (result.get('attempt') == attempt.identity and result.get('outcome') == 'handed-off'
                    and result.get('pid') in {state['owner']['pid'], *(c['pid'] for c in state['children'])})
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, RuntimeError):
        return False


def tracked_daemon_popen(cmd, *, reservation_path: Path | None = None, **kwargs):
    """Create a child and record it under the attempt's lock, so that cancelling the attempt misses neither.

    Once the reservation is gone, even a broker that runs late creates no child.
    """
    import subprocess

    if os.name == 'nt':
        kwargs['creationflags'] = kwargs.get('creationflags', 0) | subprocess.CREATE_NO_WINDOW
    supplied = kwargs.get('env')
    handoff = {name: supplied[name] for name in _CHILD_HANDOFFS if name in supplied} if supplied is not None else {}
    kwargs['env'] = environment.child_environment(supplied, handoff=handoff)
    if not handoff.get(SPAWN_OUTCOME_ENV):
        return runtime_use.runtime_popen(cmd, **kwargs)
    attempt = _dispatched_attempt(handoff[SPAWN_OUTCOME_ENV], reservation_path)
    with attempt._locked(attempt.path.parent):
        state = _dispatchable_state(attempt, reservation_path)
        state['launching'] = True
        attempt._write(state)
        try:
            process = runtime_use.runtime_popen(cmd, **kwargs)
        except OSError:
            state['launching'] = False
            attempt._write(state)
            raise
        pid = getattr(process, 'pid', None)
        if type(pid) is int:
            state.setdefault('children', []).append({'pid': pid, 'start': processes.process_start_token(pid)})
        state['launching'] = False
        try:
            attempt._write(state)
        except OSError:
            # Acceptance is already certain. Return the direct handle; the
            # incomplete reservation remains fail-closed if recovery needs it.
            pass
        return process


def _dispatched_attempt(value: str, reservation_path: Path | None) -> DaemonSpawnAttempt:
    try:
        # The broker has an explicit reservation, independent of its service environment.
        home = Path(value).parent.parent if reservation_path is not None else home_location.daecore_home()
        return _channel_attempt(value, home)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        raise OSError('invalid daemon spawn channel') from exc


def _dispatchable_state(attempt, reservation_path: Path | None) -> dict:
    try:
        return _live_spawn_state(attempt, reservation_path=reservation_path)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        raise OSError('daemon spawn attempt was cancelled or released') from exc


def publish_spawn_outcome(outcome: str, *, only_if_pending: bool = False) -> None:
    """Atomically answer the spawner. Without a writable channel the service still runs; its exit stays unclassified."""
    if outcome not in spawn_records.SPAWN_OUTCOMES:
        raise ValueError('unknown daemon spawn outcome')
    value = spawn_outcome_channel()
    if value is None:
        return
    path = Path(value)
    try:
        with DaemonSpawnAttempt._locked(path.parent):
            attempt = _channel_attempt(value, home_location.daecore_home())
            state = _live_spawn_state(attempt, receiver=True)
            if path.stat().st_size > 4096:
                return
            reservation = json.loads(path.read_text(encoding='utf-8'))
            if not spawn_records.valid_spawn_publication(reservation, path, only_if_pending=only_if_pending):
                return
            if outcome == 'handed-off':
                _record_publisher(attempt, state)
            _replace_outcome(path, {
                'schema': spawn_records.SPAWN_OUTCOME_SCHEMA_VERSION, 'attempt': reservation['attempt'],
                'outcome': outcome, 'pid': os.getpid(),
            })
    except (OSError, ValueError, TypeError, KeyError, RecursionError, RuntimeError):
        pass


def _record_publisher(attempt, state: dict) -> None:
    publisher = {'pid': os.getpid(), 'start': processes.process_start_token(os.getpid())}
    if publisher not in state['children']:
        state['children'].append(publisher)
        attempt._write(state)


def _replace_outcome(path: Path, payload: dict) -> None:
    # Do not append a second UUID to the reservation's full name: on Windows
    # that can exceed the path limit even when the reservation itself fits.
    temporary = path.with_name(f'.daemon-outcome-{uuid.uuid4().hex}.tmp')
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)


def report_spawn_failure(function):
    """Record unclassified early returns and exceptions from the serve entry."""
    from functools import wraps

    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        finally:
            publish_spawn_outcome('failed', only_if_pending=True)
    return wrapped


def spawn_wait_disposition(process) -> str:
    """Classify typed evidence; poll is only liveness, never an exit-code policy."""
    if process is None:
        return 'wait'
    reader = getattr(process, 'outcome', None)
    outcome = reader() if callable(reader) else None
    exited = False
    if outcome is None:
        try:
            exited = process.poll() is not None
        except OSError:
            return 'wait'
        if exited and callable(reader):
            # Exit observation follows all of the child's publication work.
            # The first read may have raced its final atomic result write.
            outcome = reader()
    if outcome in {'peer-startup', 'lifecycle-busy', 'handed-off'}:
        return 'wait'
    if outcome in spawn_records.SPAWN_OUTCOMES:
        return 'stop'
    return 'unknown' if exited else 'wait'


def conclude_spawn_attempt(process, *, ready: bool) -> None:
    """Clean up after a start that succeeded or failed. If the service is still starting, leave it running."""
    works = not ready and isinstance(process, DaemonSpawnAttempt) and spawn_wait_disposition(process) == 'wait'
    if not (works and process.leave()):
        finish_spawn_attempt(process)


def finish_spawn_attempt(process) -> None:
    if isinstance(process, DaemonSpawnAttempt) and not process.finish():
        diagnostics.stderr_note(
            pending_spawn_message(process.path.parent.parent) or
              f'daecore: a failed Daecore start could not be fully cleaned up; the next start retries ({process.path})',
            bounded=True,
        )
