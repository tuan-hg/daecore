"""The installation's measured sandbox level, shared by every decoder thread in this process."""
from __future__ import annotations

import json
import logging
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore._atomic_file import publish_bytes
from daecore.held_lock import acquire_held_lock
from daecore.private_files import control_directory, read_control_bytes

POLICY_REVISION = 1
_LEVELS = {'win32': 'windows-appcontainer-job', 'linux': 'linux-seccomp', 'darwin': 'macos-sandbox'}
_active = None
_binding = threading.Lock()
# Only failed publications live here. Another activation in this process can reopen the same stale receipt.
_unpublished = {}


def protections(platform):
    common = ('read', 'write', 'network', 'process')
    return (*common, 'storage', 'memory', 'parent') if platform == 'win32' else common


@dataclass(frozen=True)
class Observation:
    state: str
    allowed: tuple[str, ...] = ()
    unsupported: tuple[str, ...] = ()


def installed_decoder():
    return _active


def reading_paused():
    decoder = installed_decoder()
    return decoder is None or decoder.program is None or decoder.store.observed().state != 'held'


def decoder_identity(format):
    from daecore.document_extraction.providers import decoder_identity as package_identity

    facts = package_identity(format)
    return {**facts, 'level': _LEVELS.get(sys.platform, 'unavailable'), 'policy_revision': POLICY_REVISION}


def installation_observation(home, runtime):
    """A selected runtime without a usable observation is unverified, including after a failed install."""
    decoder = installed_decoder()
    if decoder is not None and decoder.store is None:
        return Observation('moment')
    if decoder is not None and (Path(home), Path(runtime)) == (decoder.store.home, decoder.store.runtime):
        observation = decoder.store.observed()
        return Observation('moment') if decoder.program is None and observation.state == 'held' else observation
    try:
        return RuntimeLevel(home, runtime).observed()
    except (OSError, RuntimeError):
        return Observation('moment')


def paused_reader_suffixes():
    from daecore.document_formats import DOCUMENT_EXTRACTION_SUFFIXES
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import read_runtime_pointer

    installation = home()
    runtime = read_runtime_pointer(installation / 'runtime' / 'current')
    observation = installation_observation(installation, runtime) if runtime else Observation('moment')
    return sorted(DOCUMENT_EXTRACTION_SUFFIXES) if observation.state != 'held' else []


class _ProcessDecoder:
    def __init__(self, store, program, daemon, prepare):
        self.store = store
        self.program = program
        self.daemon = daemon
        self.prepare = prepare
        self.first_survey = True
        self.lock = threading.Lock()

    def survey(self):
        # A concurrently running check already serves both callers. Never queue a second check behind it.
        if not self.lock.acquire(blocking=False):
            return
        try:
            if self.program is None and self.prepare is not None:
                self.store, self.program = self.prepare()
            if self.program is not None:
                def conclusive():
                    self.first_survey = False
                self.store.check(self.program.measure, force=self.first_survey, on_conclusive=conclusive)
        finally:
            self.lock.release()


def check_daemon_sweep():
    decoder = installed_decoder()
    if decoder is not None and decoder.daemon:
        decoder.survey()


@contextmanager
def bind_decoder(store, program, *, daemon, prepare=None, force=False):
    """A daemon may own a paused selection while its runtime pin or installation is temporarily unavailable."""
    global _active
    if (program is None and prepare is None) or (program is not None and (
            store is None or program.enrollment != store.key[1] or not callable(program))):
        raise ValueError('decoder program must belong to the selected enrollment')
    decoder = _ProcessDecoder(store, program, daemon, prepare)
    with _binding:
        if _active is not None:
            raise RuntimeError('this process already owns a decoder installation')
        if not daemon and program is not None:
            store.check(program.measure, force=force)
        _active = decoder
    try:
        yield
    finally:
        with _binding, decoder.lock:
            decoder.prepare = None
            decoder.program = None
            _active = None


class RuntimeLevel:
    """The parent's private receipt goes with its runtime, outside the private program and base grants."""

    def __init__(self, home, runtime):
        from daecore import runtime_use
        from daecore.security.key_material import home_identity

        self.home = Path(home)
        self.runtime = Path(runtime)
        self.pool = runtime_use.runtime_control_directory(self.home)
        record = runtime_use.runtime_use_record(runtime)
        installation = home_identity(home=self.home)
        if (not installation or not record or self.runtime.parent != self.home / 'runtime'
                or Path(record['control']) != self.pool):
            raise OSError('decoder level requires an enrolled runtime of this installation')
        self.key = (installation, record['id'], sys.platform, POLICY_REVISION)
        self.path = self.runtime / 'decoder-control' / 'level.json'
        self._cache = None

    def activate(self, program, *, daemon, force=False):
        """One enrolled launcher per daemon lifetime or CLI invocation, visible to all its threads."""
        return bind_decoder(self, program, daemon=daemon, force=force)

    @contextmanager
    def _control(self, *, create=False):
        from daecore import runtime_use

        with control_directory(self.runtime):
            record = runtime_use.runtime_use_record(self.runtime)
            if not record or record['id'] != self.key[1] or Path(record['control']) != self.pool:
                raise OSError('decoder runtime enrollment changed')
            with control_directory(self.path.parent, private=True, create=create):
                yield

    def discard(self):
        """Relocation retires this measurement under its offline fence before copying the runtime."""
        try:
            with self._control():
                self.path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass

    def _read(self):
        try:
            data = json.loads(read_control_bytes(self.path, max_bytes=8192))
        except FileNotFoundError:
            return {}
        if data['key'] != list(self.key):
            return {}
        allowed = set(protections(self.key[2]))
        if (data['last'] not in (None, 'held', 'below')
                or any(not isinstance(data[name], dict) or not data[name].keys() <= allowed
                       or not set(data[name].values()) <= {'allowed', 'unsupported'} for name in ('failed', 'missing'))
                or bool(data['missing']) != (data['last'] == 'below')):
            raise ValueError('invalid decoder level observation')
        return data

    @staticmethod
    def _observation(data):
        missing = data.get('missing', {})
        if missing:
            return Observation('below', tuple(sorted(op for op, outcome in missing.items() if outcome == 'allowed')),
                               tuple(sorted(op for op, outcome in missing.items() if outcome == 'unsupported')))
        return Observation('held' if data.get('last') == 'held' and not data.get('failed')
                           and not data.get('unavailable') else 'moment')

    def observed(self):
        # Only the parent publishes, by atomic replacement. Avoid reopening a private directory chain
        # per native file, while seeing a new observation even if a different process published it.
        pending = _unpublished.get(self.key)
        if pending is not None:
            return self._observation(pending)
        try:
            info = self.path.stat()
            stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            cached = self._cache
            if cached is not None and cached[0] == stamp:
                return cached[1]
            with self._control():
                observation = self._observation(self._read())
            self._cache = stamp, observation
            return observation
        except (OSError, ValueError, KeyError, TypeError):
            return Observation('moment')

    def check(self, measure, *, force=False, on_conclusive=None):
        """Only a first daemon survey rechecks a held level. A busy measurer leaves its receipt authoritative."""
        if not force and (previous := self.observed()).state == 'held':
            return previous
        try:
            with self._control(create=True):
                lock = acquire_held_lock(self.path.with_suffix('.lock'), purpose='decoder-level')
                if lock is None:
                    return self.observed()
                with lock:
                    try:
                        old = self._read()
                    except (ValueError, KeyError, TypeError):
                        old = {}
                    durable = old
                    pending = _unpublished.get(self.key)
                    if pending is not None:
                        # A separate process may also have found a failure since our publication failed.
                        old = {**old, 'failed': {**old.get('failed', {}), **pending['failed']},
                               'missing': {**old.get('missing', {}), **pending['missing']}}
                        if old['missing']:
                            old['last'] = 'below'
                        if pending.get('unavailable'):
                            old['unavailable'] = True
                    previous = self._observation(old)
                    if not force and previous.state == 'held':
                        return previous
                    try:
                        evidence = measure(self.pool) if measure is not None else {}
                    except (OSError, RuntimeError, ImportError, AttributeError):
                        evidence = {}
                    required = protections(self.key[2])
                    failed = {k: evidence[k] for k in required if evidence.get(k) in {'allowed', 'unsupported'}}
                    last, missing = old.get('last'), old.get('missing', {}).copy()
                    held = all(evidence.get(k) == 'denied' for k in required)
                    if on_conclusive is not None and (held or failed):
                        on_conclusive()
                    if held:
                        last, missing = 'held', {}
                    else:
                        earlier = old.get('failed', {})
                        for k in failed:
                            if k in earlier:
                                missing[k] = failed[k]
                        # A failure seen beside a working control stays until a check shows that protection denied.
                        failed = {**{k: v for k, v in earlier.items() if evidence.get(k) != 'denied'}, **failed}
                        if missing:
                            last = 'below'
                    data = dict(key=list(self.key), last=last, failed=failed, missing=missing)
                    if measure is None or (old.get('unavailable') and not held):
                        data['unavailable'] = True  # Provisioning could not supply a launcher for this runtime.
                    if data != durable:
                        try:
                            publish_bytes(self.path, json.dumps(data, sort_keys=True).encode())
                        except OSError:
                            if self._observation(data).state != 'held':
                                _unpublished[self.key] = data
                                if self._observation(durable).state == 'held':
                                    try:
                                        self.path.unlink(missing_ok=True)
                                    except OSError:
                                        logging.getLogger(__name__).exception('Could not invalidate the held decoder receipt')
                            raise
                    _unpublished.pop(self.key, None)
                    return self._observation(data)
        except (OSError, ValueError, KeyError, TypeError):
            return self.observed()
