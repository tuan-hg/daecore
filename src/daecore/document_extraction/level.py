"""The measured level of a runtime's reader sandbox: whether checks on this device saw every protection hold."""
from __future__ import annotations

import json
import logging
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from daecore._atomic_file import publish_bytes
from daecore.held_lock import acquire_held_lock
from daecore.private_files import control_directory, read_control_bytes

POLICY_REVISION = 1
_FAILURES = {'allowed', 'unsupported'}
_REASON_CHARACTERS = 440
# Only receipts that could not be stored live here. Another store of this process can open the same stale file.
_unpublished = {}


def protections(platform):
    common = ('read', 'write', 'network', 'process')
    return (*common, 'storage', 'memory', 'parent') if platform == 'win32' else common


@dataclass(frozen=True)
class Observation:
    """Documents are read only while the state is ``held``. ``stopped`` says why the reader could not be set up."""

    state: str
    allowed: tuple[str, ...] = ()
    unsupported: tuple[str, ...] = ()
    stopped: str = ''


@dataclass(frozen=True)
class Receipt:
    """What the checks of one runtime found: each protection that one check saw fail, and each that a second confirmed
    to be missing."""

    last: str | None = None
    failed: dict[str, str] = field(default_factory=dict)
    missing: dict[str, str] = field(default_factory=dict)
    # Why the last setup supplied no launcher for this runtime. True once a later one did, until a check holds.
    unavailable: bool | str = False

    @classmethod
    def parse(cls, data, known):
        last, failed, missing = data['last'], data['failed'], data['missing']
        if (last not in (None, 'held', 'below') or bool(missing) != (last == 'below')
                or not all(_outcomes(part, known) for part in (failed, missing))):
            raise ValueError('invalid decoder level observation')
        return cls(last, failed, missing, data.get('unavailable', False))

    def payload(self, key):
        data = {'key': list(key), 'last': self.last, 'failed': self.failed, 'missing': self.missing}
        if self.unavailable:
            data['unavailable'] = self.unavailable
        return json.dumps(data, sort_keys=True).encode()

    def observation(self):
        stopped = self.unavailable if isinstance(self.unavailable, str) else ''
        if self.missing:
            allowed, unsupported = (tuple(sorted(name for name, seen in self.missing.items() if seen == outcome))
                                    for outcome in ('allowed', 'unsupported'))
            return Observation('below', allowed, unsupported, stopped)
        held = self.last == 'held' and not self.failed and not self.unavailable
        return Observation('held' if held else 'moment', stopped=stopped)

    def joined(self, other):
        """The findings of both. Another process may have stored a failure since ``other`` could not be."""
        missing = {**self.missing, **other.missing}
        return Receipt('below' if missing else self.last, {**self.failed, **other.failed}, missing,
                       self.unavailable or other.unavailable)

    def after(self, evidence, required):
        """The receipt once another check was made. A failure stays until a check shows that protection denied, and
        ``below`` until one check shows them all denied. An inconclusive check changes nothing."""
        if _all_denied(evidence, required):
            return Receipt('held')
        failed = _failures(evidence, required)
        missing = {**self.missing, **{name: outcome for name, outcome in failed.items() if name in self.failed}}
        earlier = {name: outcome for name, outcome in self.failed.items() if evidence.get(name) != 'denied'}
        return Receipt('below' if missing else self.last, {**earlier, **failed}, missing, bool(self.unavailable))


def _outcomes(value, known):
    return isinstance(value, dict) and value.keys() <= set(known) and set(value.values()) <= _FAILURES


def _all_denied(evidence, required):
    return all(evidence.get(name) == 'denied' for name in required)


def _failures(evidence, required):
    return {name: evidence[name] for name in required if evidence.get(name) in _FAILURES}


def _conclusive(evidence, required):
    return _all_denied(evidence, required) or bool(_failures(evidence, required))


def _evidence(measure, outside):
    """What a check saw, or nothing when it could not run."""
    try:
        return measure(outside)
    except (OSError, RuntimeError, ImportError, AttributeError):
        return {}


class RuntimeLevel:
    """One runtime's receipt. It stays beside the runtime, outside everything the reader may open."""

    def __init__(self, home, runtime):
        from daecore import runtime_use
        from daecore.security.key_material import home_identity

        self.home = Path(home)
        self.runtime = Path(runtime)
        self.pool = runtime_use.runtime_control_directory(self.home)
        enrollment, installation = self._enrollment(), home_identity(home=self.home)
        if not (enrollment and installation) or self.runtime.parent != self.home / 'runtime':
            raise OSError('decoder level requires an enrolled runtime of this installation')
        self.key = (installation, enrollment, sys.platform, POLICY_REVISION)
        self.path = self.runtime / 'decoder-control' / 'level.json'
        self._required = protections(sys.platform)
        self._cache = None

    def _enrollment(self):
        """The runtime's own id, if this installation set it up."""
        from daecore import runtime_use

        record = runtime_use.runtime_use_record(self.runtime)
        return record['id'] if record and Path(record['control']) == self.pool else None

    @contextmanager
    def _control(self, *, create=False):
        with control_directory(self.runtime):
            if self._enrollment() != self.key[1]:
                raise OSError('decoder runtime enrollment changed')
            with control_directory(self.path.parent, private=True, create=create):
                yield

    def discard(self):
        """Forget what was measured, as before a move, or once the sandbox was set up again."""
        try:
            with self._control():
                self.path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass

    def _stored(self):
        """The stored receipt, or None when there is none for this key."""
        try:
            data = json.loads(read_control_bytes(self.path, max_bytes=8192))
        except FileNotFoundError:
            return None
        return Receipt.parse(data, self._required) if data['key'] == list(self.key) else None

    def observed(self):
        # Only the parent publishes, by atomic replacement. Avoid reopening a private directory chain
        # per native file, while seeing a new observation even if a different process published it.
        pending = _unpublished.get(self.key)
        if pending is not None:
            return pending.observation()
        try:
            info = self.path.stat()
            stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            cached = self._cache
            if cached is None or cached[0] != stamp:
                with self._control():
                    cached = stamp, (self._stored() or Receipt()).observation()
                self._cache = cached
            return cached[1]
        except (OSError, ValueError, KeyError, TypeError):
            return Observation('moment')

    def check(self, measure, *, force=False, on_conclusive=None):
        """Only a first daemon survey rechecks a held level. A busy measurer leaves its receipt authoritative."""
        def checked(known):
            if not force and known.observation().state == 'held':
                return known
            evidence = _evidence(measure, self.pool)
            if on_conclusive is not None and _conclusive(evidence, self._required):
                on_conclusive()
            return known.after(evidence, self._required)

        if not force and (previous := self.observed()).state == 'held':
            return previous
        return self._update(checked)

    def setup_stopped(self, reason):
        """Pause reading until a check holds, and keep the reason for Doctor while no later setup gets further."""
        text = ''.join(char if char.isprintable() else ' ' for char in reason)
        return self._update(lambda known: replace(known, unavailable=text[:_REASON_CHARACTERS]))

    def _update(self, change):
        """Store what ``change`` makes of the known receipt."""
        try:
            with self._control(create=True):
                lock = acquire_held_lock(self.path.with_suffix('.lock'), purpose='decoder-level')
                if lock is None:
                    return self.observed()
                with lock:
                    stored, known = self._known()
                    receipt = change(known)
                    if receipt != stored:
                        self._publish(receipt, stored)
                    _unpublished.pop(self.key, None)
                    return receipt.observation()
        except (OSError, ValueError, KeyError, TypeError):
            return self.observed()

    def _known(self):
        """The stored receipt, and the same with a finding that could not be stored."""
        try:
            stored = self._stored()
        except (ValueError, KeyError, TypeError):
            stored = None
        known, pending = stored or Receipt(), _unpublished.get(self.key)
        return stored, known if pending is None else known.joined(pending)

    def _publish(self, receipt, stored):
        """Store a receipt. When that fails, a level that no longer holds still pauses this process and the others."""
        try:
            publish_bytes(self.path, receipt.payload(self.key))
        except OSError:
            if receipt.observation().state != 'held':
                _unpublished[self.key] = receipt
                if stored is not None and stored.observation().state == 'held':
                    self._invalidate()
            raise

    def _invalidate(self):
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            logging.getLogger(__name__).exception('Could not invalidate the held decoder receipt')
