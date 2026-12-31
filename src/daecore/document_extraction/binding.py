"""The one document reader that this process may use, and what waits while its sandbox is not known to hold."""
from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path

from daecore.document_extraction.level import Observation, RuntimeLevel

_active = None
_binding = threading.Lock()


def installed_decoder():
    return _active


def reading_paused():
    decoder = installed_decoder()
    return decoder is None or decoder.program is None or decoder.store.observed().state != 'held'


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
                self.store.check(self.program.measure, force=self.first_survey, on_conclusive=self._surveyed)
        finally:
            self.lock.release()

    def _surveyed(self):
        self.first_survey = False


def check_daemon_sweep():
    decoder = installed_decoder()
    if decoder is not None and decoder.daemon:
        decoder.survey()


@contextmanager
def bind_decoder(store, program, *, daemon, prepare=None, force=False):
    """One enrolled launcher per daemon lifetime or command, visible to all its threads. A daemon may own a paused
    selection while its runtime pin or installation is temporarily unavailable."""
    global _active
    _require_usable(store, program, prepare)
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


def _require_usable(store, program, prepare):
    if program is None:
        usable = prepare is not None
    else:
        usable = store is not None and program.enrollment == store.key[1] and callable(program)
    if not usable:
        raise ValueError('decoder program must belong to the selected enrollment')
