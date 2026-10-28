"""Reserve, track and settle one daemon start across process handoffs."""
from __future__ import annotations

import contextlib
import errno
import json
import os
import threading
import time
import uuid
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore.relay_support import (
    diagnostics,
    environment,
    identity,
    protocol,
    spawn_process,
    startup_files,
)

SPAWN_OUTCOME_ENV = 'DAECORE_SPAWN_OUTCOME'



SPAWN_OUTCOME_SCHEMA_VERSION = 1



_SPAWN_OUTCOMES = frozenset({
    'peer-startup', 'lifecycle-busy', 'handed-off', 'disabled', 'uninstalled', 'maintenance', 'failed',
})



def _pending_spawn_path(home: Path) -> Path:
    return startup_files.lifecycle_control_dir(home) / 'spawn-pending.json'



SPAWN_RECOVERY_WAIT_SEC = 3 * 300.0 + 15.0



def _read_spawn_pending(path: Path) -> dict:
    if path.stat().st_size > 4096:
        raise ValueError('oversized pending spawn record')
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or not protocol.is_lower_hex(payload.get('attempt'), 32):
        raise ValueError('invalid pending spawn record')
    return payload



def _write_spawn_pending(path: Path, payload: dict) -> None:
    """Replace metadata without losing the original reservation on interruption."""
    temporary = path.with_suffix('.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)



def _read_spawn_progress(payload, path, reason):
    attempt = None
    state = None
    raw_state = {}
    value = payload.get('path')
    if isinstance(value, str) and Path(value).is_absolute() and Path(value).name == f".daemon-outcome-{payload['attempt']}.json":
        attempt = DaemonSpawnAttempt.__new__(DaemonSpawnAttempt)
        attempt.path = Path(value)
        attempt.identity = payload['attempt']
        attempt.process = None
        attempt.pending_path = path
        try:
            state = raw_state = attempt._read()
        except (OSError, ValueError, KeyError, TypeError):
            reason = 'its progress record is missing or unreadable'
            try:
                if attempt.state_path.stat().st_size <= 16384:
                    raw_state = json.loads(attempt.state_path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                pass
    else:
        reason = payload.get('recovery_reason') or reason or 'its start record is incomplete'
    if not isinstance(raw_state, dict):
        raw_state = {}
    return attempt, state, raw_state, reason



def _spawn_recovery_snapshot(home: Path):
    """Read independently durable ownership and time even if child state is lost."""
    path = _pending_spawn_path(home)
    try:
        stamp = path.stat().st_mtime
    except FileNotFoundError:
        return None
    damaged = False
    reason = None
    try:
        payload = _read_spawn_pending(path)
    except (OSError, ValueError):
        # Older or damaged reservations have no readable recorded write time.
        # Preserve their last write time once in a repaired envelope; polling
        # and subsequent cancellation must not restart the recovery allowance.
        payload = {'attempt': uuid.uuid4().hex}
        damaged = True
        reason = 'its start record is unreadable'
    attempt, state, raw_state, reason = _read_spawn_progress(payload, path, reason)
    owner = payload.get('owner', raw_state.get('owner'))
    for key, default in (('written_at', min(stamp, time.time())), ('startup_allowance_sec', SPAWN_RECOVERY_WAIT_SEC)):
        value = payload.get(key)
        minimum = SPAWN_RECOVERY_WAIT_SEC if key == 'startup_allowance_sec' else 0
        maximum = threading.TIMEOUT_MAX if key == 'startup_allowance_sec' else time.time()
        if type(value) not in (int, float) or not minimum <= value <= maximum:
            payload[key] = default
            damaged = True
    if 'owner' not in payload:
        payload['owner'] = owner
        damaged = True
    if damaged and reason:
        payload['recovery_reason'] = reason
    remaining = max(0.0, payload['written_at'] + payload['startup_allowance_sec'] - time.time())
    children = raw_state.get('children', [])
    if not isinstance(children, list) or raw_state.get('attempt') != payload['attempt']:
        children = []
    children = [child for child in children[:128] if isinstance(child, dict) and set(child) == {'pid', 'start'}]
    owner_status = spawn_process._spawn_record_status(owner)
    child_statuses = [spawn_process._spawn_record_status(child) for child in children]
    if state is not None:
        if state.get('settling'):
            reason = 'cleanup after it failed was interrupted'
        elif state.get('launching'):
            reason = 'launching its process was interrupted'
        elif 'unknown' in child_statuses:
            reason = 'a process it launched cannot be identified'
        elif owner_status == 'unknown':
            reason = 'the process that began it cannot be identified'
    return {
        'path': path, 'payload': payload, 'attempt': attempt, 'state': state,
        'owner': owner_status, 'children': children, 'child_statuses': child_statuses,
        'remaining': remaining, 'reason': reason, 'damaged': damaged,
    }



def pending_spawn_active(home: Path) -> bool:
    """Observe a live, unsettled start without repairing or adopting anything.

    A reservation's age or mere presence proves no process is starting. Only
    a matching process incarnation can support this advisory status.
    """
    snapshot = _spawn_recovery_snapshot(home)
    if snapshot is None:
        return False
    state = snapshot['state'] or {}
    if state.get('settled') or state.get('cancelled') or snapshot['payload'].get('cancelled'):
        return False
    return snapshot['owner'] == 'live' or 'live' in snapshot['child_statuses']



def pending_spawn_message(home: Path) -> str | None:
    """One actionable line for both native relays and package-backed callers."""
    import math

    try:
        snapshot = _spawn_recovery_snapshot(home)
    except OSError:
        return (f'daecore: the record of an earlier Daecore start cannot be read '
                f'({_pending_spawn_path(home)}), so how long to wait is unknown.')
    if snapshot is None:
        return None
    reason = snapshot['reason'] or 'it has not finished'
    if snapshot['owner'] == 'live':
        reason = 'the process that began it is still running'
    elif 'live' in snapshot['child_statuses']:
        reason = 'a process it launched is still running'
    return (f"daecore: an earlier Daecore start is still in progress ({reason}); a new start "
            f"waits at least {math.ceil(snapshot['remaining'])}s more. Its record: {snapshot['path']}.")



def _settle_recovery_children(publication_home, snapshot) -> bool:
    """Settle proven children under the dispatch and pidfile publication locks."""
    children = spawn_process._spawn_child_tree(snapshot['children'])
    statuses = [spawn_process._spawn_record_status(child) for child in children]
    protection = spawn_process._spawn_children_protection(publication_home, children)
    if protection is None and 'live' in statuses:
        return False
    if protection is False:
        for child, status in zip(children, statuses, strict=True):
            if status == 'live' and not spawn_process._stop_spawn_process(child, home=publication_home):
                return False
    return True



def _retire_spawn_recovery(home, path, attempt, snapshot) -> bool:
    """Retire an expired reservation once its remaining processes are accounted for."""
    # Unknown publication authorizes no stop. After the bound, lost
    # evidence may retire only when no recorded child is proven live.
    # The one election serializes retirement and its audit line. No
    # later contender can repeatedly announce the same stale record.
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
    # The dispatch lock proves a broker is still alive even after its
    # requester dies. Never retire its authority while it can create a child.
    with contextlib.ExitStack() as held:
        directories = [home / 'relay']
        if attempt is not None:
            directories.append(attempt.path.parent)
        locked = []
        for directory in directories:
            if file_probe.path_exists(directory) and not any(os.path.samefile(directory, other) for other in locked):
                held.enter_context(DaemonSpawnAttempt._locked(directory))
                locked.append(directory)
        publication_home = attempt.path.parent.parent if attempt is not None else home
        held.enter_context(spawn_process.pidfile_publication_lock(identity.pidfile_path(publication_home)))
        snapshot = _spawn_recovery_snapshot(home)
        if snapshot is None:
            return True
        if snapshot['owner'] == 'live' or snapshot['remaining'] > 0:
            return False
        if not _settle_recovery_children(publication_home, snapshot):
            return False
        return _retire_spawn_recovery(home, path, attempt, snapshot)



def settle_pending_spawn(home: Path) -> bool:
    """Recover a previous unsettled attempt while holding spawn.lock.

    Proven live owners are never expired, and proven live children must be
    settled. Lost evidence after owner death or an unobservable owner has a
    bounded lifetime: startup/lifetime leases still enforce one serving daemon.
    """
    path = _pending_spawn_path(home)
    try:
        snapshot = _spawn_recovery_snapshot(home)
        if snapshot is None:
            return True
        payload, attempt, state = (snapshot[key] for key in ('payload', 'attempt', 'state'))
        if snapshot['damaged']:
            _write_spawn_pending(path, payload)
        cancelled = payload.get('cancelled') or (state or {}).get('cancelled')
        if state and (state.get('settled') or snapshot['owner'] == 'gone' or cancelled):
            interrupted = state.get('launching') or state.get('settling')
            if not interrupted or 'live' in snapshot['child_statuses']:
                if attempt.finish():
                    return True
        snapshot = _spawn_recovery_snapshot(home)
        if snapshot is None:
            return True
        if snapshot['owner'] == 'live' or snapshot['remaining'] > 0:
            return False
        return _settle_expired_spawn(home, path, attempt)
    except FileNotFoundError:
        return not file_probe.path_exists(path)
    except (OSError, ValueError, KeyError, TypeError):
        return False



class DaemonSpawnAttempt:
    """One private result channel plus a direct or brokered child monitor."""

    def __init__(self, env: dict[str, str], *, handoff: bool = False) -> None:
        directory = identity.daecore_home() / 'relay'
        directory.mkdir(parents=True, exist_ok=True)
        self.identity = uuid.uuid4().hex
        self.path = directory / f'.daemon-outcome-{self.identity}.json'
        self.process = None
        self.pending_path = None
        with self._locked(directory):
            self._sweep_stale(directory)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump({'schema': SPAWN_OUTCOME_SCHEMA_VERSION, 'attempt': self.identity,
                           'outcome': 'handed-off' if handoff else 'pending',
                           **({'pid': os.getpid()} if handoff else {})}, stream)
            self._write({
                'schema': SPAWN_OUTCOME_SCHEMA_VERSION, 'attempt': self.identity,
                'owner': {'pid': os.getpid(), 'start': identity.process_start_token(os.getpid())},
                'children': [],
            })
        env[SPAWN_OUTCOME_ENV] = str(self.path)

    @property
    def state_path(self) -> Path:
        # Older managed runtimes publish schema-1 outcomes by replacing the
        # entire result. Their admission receipt must not erase child custody.
        return self.path.with_name(f'.daemon-start-{self.identity}.json')

    def reserve(self, startup_allowance_sec: float = SPAWN_RECOVERY_WAIT_SEC) -> None:
        path = _pending_spawn_path(identity.daecore_home())
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked(self.path.parent):
            state = self._read()
            with path.open('x', encoding='utf-8') as stream:
                json.dump({
                    'attempt': self.identity, 'path': str(self.path), 'owner': state['owner'],
                    'written_at': time.time(), 'startup_allowance_sec': max(SPAWN_RECOVERY_WAIT_SEC, startup_allowance_sec),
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
        if (
            not isinstance(payload, dict)
            or payload.get('schema') != SPAWN_OUTCOME_SCHEMA_VERSION
            or payload.get('attempt') != self.identity
            or not protocol.is_lower_hex(self.identity, 32)
            or self.path.name != f'.daemon-outcome-{self.identity}.json'
            or not isinstance(payload.get('children'), list)
            or len(payload['children']) > 128
            or any(not isinstance(child, dict) or set(child) != {'pid', 'start'}
                   or type(child['pid']) is not int or not 0 < child['pid'] <= identity._PID_MAX
                   or (child['start'] is not None and not isinstance(child['start'], str))
                   for child in payload['children'])
        ):
            raise ValueError('spawn reservation identity changed')
        return payload

    def _write(self, payload: dict) -> None:
        # Callers hold the result lock; a partial write fails closed on recovery.
        with self.state_path.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())

    def _release_pending(self) -> None:
        if self.pending_path is not None and file_probe.path_exists(self.pending_path):
            state = _read_spawn_pending(self.pending_path)
            if state.get('attempt') == self.identity:
                self.pending_path.unlink(missing_ok=True)

    def finish(self) -> bool:
        """Cancel dispatch, settle children, then retire the attempt's authority."""
        try:
            if not file_probe.path_exists(self.state_path):
                return self.pending_path is None or not file_probe.path_exists(self.pending_path) or (
                    _read_spawn_pending(self.pending_path).get('attempt') != self.identity
                )
            if self.pending_path is not None:
                # Cancellation must remain visible even when a paused broker
                # holds the result lock longer than this waiter's lock budget.
                pending = _read_spawn_pending(self.pending_path)
                if pending.get('attempt') != self.identity:
                    return False
                _write_spawn_pending(self.pending_path, {**pending, 'cancelled': True})
            with self._locked(self.path.parent), spawn_process.pidfile_publication_lock(identity.pidfile_path(self.path.parent.parent)):
                state = self._read()
                if state.get('settled'):
                    self._release_pending()
                    self.path.unlink(missing_ok=True)
                    self.state_path.unlink(missing_ok=True)
                    return True
                state['cancelled'] = True
                children = state['children'] = spawn_process._spawn_child_tree(state.get('children', []))
                self._write(state)
                protection = spawn_process._spawn_children_protection(self.path.parent.parent, children)
                if protection is None:
                    return False
                if not protection:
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
                    if interrupted or state.get('launching') or not all(settled):
                        return False
                state['settled'] = True
                self._write(state)
                self._release_pending()
                self.path.unlink(missing_ok=True)
                self.state_path.unlink()
            poll = getattr(self.process, 'poll', None)
            if callable(poll):
                poll()  # Reap a directly owned POSIX child.
            return True
        except (OSError, ValueError, KeyError, TypeError):
            # The next elected spawner retries settlement or bounded recovery.
            return False

    @staticmethod
    @contextlib.contextmanager
    def _locked(directory: Path):
        # Publication replaces the result inode. Serialize on a separate,
        # persistent file so close and stale cleanup cannot race that replace.
        # This lock is independent of spawn.lock, held by the waiting spawner.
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

    @staticmethod
    def _sweep_stale(directory: Path) -> None:
        import re

        # reserve() shares this publication lock with the sweep. The external
        # reservation, not a state-file flag, protects both named artifacts.
        protected = set()
        try:
            pending = _read_spawn_pending(_pending_spawn_path(directory.parent))
            outcome = Path(pending['path'])
            protected = {outcome, outcome.with_name(f".daemon-start-{pending['attempt']}.json")}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError):
            return  # Cannot prove which artifacts a damaged record still owns.
        # Age out unreferenced leftovers after a day, at most 128 per attempt.
        # Include the longer temporary names used by earlier publishers.
        cutoff = time.time() - 86400
        removed = 0
        with os.scandir(directory) as entries:
            for entry in entries:
                if not re.fullmatch(
                    r'\.daemon-(?:outcome-[0-9a-f]{32}\.(?:json(?:\.[0-9a-f]{32}\.tmp)?|tmp)|start-[0-9a-f]{32}\.json)',
                    entry.name,
                ):
                    continue
                if Path(entry.path) in protected:
                    continue
                try:
                    if entry.is_file(follow_symlinks=False) and entry.stat().st_mtime < cutoff:
                        os.unlink(entry.path)
                        removed += 1
                        if removed >= 128:
                            break
                except (OSError, ValueError, AttributeError):
                    pass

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
        if (
            not isinstance(payload, dict)
            or set(payload) != {'schema', 'attempt', 'outcome', 'pid'}
            or type(payload.get('schema')) is not int
            or payload['schema'] != SPAWN_OUTCOME_SCHEMA_VERSION
            or payload.get('attempt') != self.identity
            or not isinstance(payload.get('outcome'), str)
            or payload.get('outcome') not in _SPAWN_OUTCOMES
            or type(payload.get('pid')) is not int
            or payload['pid'] <= 0
        ):
            return None
        return payload['outcome']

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
    attempt = DaemonSpawnAttempt.__new__(DaemonSpawnAttempt)
    attempt.path = path
    attempt.identity = path.stem.removeprefix('.daemon-outcome-')
    if (not path.is_absolute() or path.parent.resolve() != (home / 'relay').resolve()
            or not protocol.is_lower_hex(attempt.identity, 32)
            or path.name != f'.daemon-outcome-{attempt.identity}.json'
            or not file_probe.path_is_file(path) or not file_probe.path_is_file(attempt.state_path)
            or not file_probe.path_is_file(path.parent / '.daemon-outcomes.lock')):
        raise ValueError('invalid daemon spawn channel')
    return attempt



def _live_spawn_state(attempt, *, reservation_path=None, receiver=False):
    state = attempt._read()
    if (state.get('cancelled') or state.get('settled')
            or spawn_process._spawn_record_status(state.get('owner')) != 'live'):
        raise ValueError('daemon spawn owner is no longer live')
    if state.get('reserved'):
        pending = _read_spawn_pending(reservation_path or _pending_spawn_path(attempt.path.parent.parent))
        if (pending.get('attempt') != attempt.identity or pending.get('path') != str(attempt.path)
                or pending.get('owner') != state['owner'] or pending.get('cancelled')):
            raise ValueError('daemon spawn reservation was released')
    if receiver:
        current = {'pid': os.getpid(), 'start': identity.process_start_token(os.getpid())}
        if not current['start'] or current not in spawn_process._spawn_child_tree(state['children']):
            raise ValueError('process is not a child of this daemon spawn')
    return state



def relinquish_spawn_outcome() -> None:
    """End this process's publication ownership after bind or handoff."""
    environment.handoff_value(SPAWN_OUTCOME_ENV, consume=True)



def spawn_outcome_channel() -> str | None:
    """The current child's live, home-bound channel, or no handoff authority."""
    value = environment.handoff_value(SPAWN_OUTCOME_ENV)
    if not value:
        return None
    try:
        attempt = _channel_attempt(value, identity.daecore_home())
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
        attempt = _channel_attempt(value, identity.daecore_home())
        with attempt._locked(attempt.path.parent):
            state = _live_spawn_state(attempt, receiver=True)
            result = json.loads(attempt.path.read_text(encoding='utf-8'))
            return (result.get('attempt') == attempt.identity and result.get('outcome') == 'handed-off'
                    and result.get('pid') in {state['owner']['pid'], *(c['pid'] for c in state['children'])})
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, RuntimeError):
        return False



def tracked_daemon_popen(cmd, *, reservation_path: Path | None = None, **kwargs):
    """Serialize child creation/identity publication with attempt cancellation.

    The broker and serve handoff use the same reservation as the spawner.
    Removing it prevents even a broker dispatched after the caller timed out
    from creating a child. Holding its lock covers the creation-to-record gap.
    """
    import subprocess

    if os.name == 'nt':
        kwargs['creationflags'] = kwargs.get('creationflags', 0) | subprocess.CREATE_NO_WINDOW
    supplied = kwargs.get('env')
    kwargs['env'] = environment.child_environment(supplied, handoff={
        name: supplied[name] for name in (SPAWN_OUTCOME_ENV, 'DAECORE_SERVE_HANDOFF',
                                         'DAECORE_INSTALL_TRANSACTION_ID', 'DAECORE_SEED_VENV')
        if supplied is not None and name in supplied
    })
    value = supplied.get(SPAWN_OUTCOME_ENV) if supplied is not None else None
    if not value:
        return runtime_use.runtime_popen(cmd, **kwargs)
    try:
        # The broker has an explicit reservation, independent of its service environment.
        home = Path(value).parent.parent if reservation_path is not None else identity.daecore_home()
        attempt = _channel_attempt(value, home)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        raise OSError('invalid daemon spawn channel') from exc
    with attempt._locked(attempt.path.parent):
        try:
            state = _live_spawn_state(attempt, reservation_path=reservation_path)
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
            raise OSError('daemon spawn attempt was cancelled or released') from exc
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
            state.setdefault('children', []).append({'pid': pid, 'start': identity.process_start_token(pid)})
        state['launching'] = False
        try:
            attempt._write(state)
        except OSError:
            # Acceptance is already certain. Return the direct handle; the
            # incomplete reservation remains fail-closed if recovery needs it.
            pass
        return process



def publish_spawn_outcome(outcome: str, *, only_if_pending: bool = False) -> None:
    """Atomically answer the spawner without changing the CLI exit contract.

    An absent or unwritable channel never changes serving admission. Its
    consumer treats missing evidence as an unclassified exit, never a peer
    startup or permission to try another launcher.
    """
    if outcome not in _SPAWN_OUTCOMES:
        raise ValueError('unknown daemon spawn outcome')
    value = spawn_outcome_channel()
    if value is None:
        return
    path = Path(value)
    # Do not append a second UUID to the reservation's full name: on Windows
    # that can exceed the path limit even when the reservation itself fits.
    temporary = path.with_name(f'.daemon-outcome-{uuid.uuid4().hex}.tmp')
    try:
        with DaemonSpawnAttempt._locked(path.parent):
            attempt = _channel_attempt(value, identity.daecore_home())
            state = _live_spawn_state(attempt, receiver=True)
            if path.stat().st_size > 4096:
                return
            reservation = json.loads(path.read_text(encoding='utf-8'))
            if (
                not isinstance(reservation, dict)
                or reservation.get('schema') != SPAWN_OUTCOME_SCHEMA_VERSION
                or not protocol.is_lower_hex(reservation.get('attempt'), 32)
                or path.name != f".daemon-outcome-{reservation['attempt']}.json"
                # Handoff is pending until the successor decides admission.
                or (only_if_pending and (not isinstance(reservation.get('outcome'), str)
                                         or reservation['outcome'] not in {'pending', 'handed-off'}))
            ):
                return
            if outcome == 'handed-off':
                publisher = {'pid': os.getpid(), 'start': identity.process_start_token(os.getpid())}
                if publisher not in state['children']:
                    state['children'].append(publisher)
                    attempt._write(state)
            payload = {
                'schema': SPAWN_OUTCOME_SCHEMA_VERSION, 'attempt': reservation['attempt'],
                'outcome': outcome, 'pid': os.getpid(),
            }
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
    except (OSError, ValueError, TypeError, KeyError, RecursionError, RuntimeError):
        pass
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass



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
    if outcome in _SPAWN_OUTCOMES:
        return 'stop'
    return 'unknown' if exited else 'wait'



def finish_spawn_attempt(process) -> None:
    if isinstance(process, DaemonSpawnAttempt) and not process.finish():
        diagnostics.stderr_note(
            pending_spawn_message(process.path.parent.parent) or
              f'daecore: a failed Daecore start could not be fully cleaned up; the next start retries ({process.path})',
            bounded=True,
        )
