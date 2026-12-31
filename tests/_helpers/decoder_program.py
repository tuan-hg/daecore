"""Test-owned reader program for transport and ingestion tests with a held receipt."""
from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
from contextlib import contextmanager
from pathlib import Path

from daecore import runtime_use
from daecore.document_extraction import binding, level, session
from daecore.runtime_enrollment import enroll_runtime
from daecore.security.key_material import home_identity
from daecore.subprocesses import no_window_kwargs


def command():
    entry = Path(session.__file__).with_name('entry.py')
    libraries = dict.fromkeys(sysconfig.get_path(name) for name in ('purelib', 'platlib'))
    args = [Path(__file__).with_name('plain_entry.py'), entry]
    return [sys._base_executable, '-I', '-B', '-S', '-u', *map(str, args), *libraries]


def launch():
    return runtime_use.runtime_popen(command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     **(no_window_kwargs() if os.name == 'nt' else {'start_new_session': True}))


def runtime(home, suffix):
    home_identity(home=home, create=True)
    path = home / 'runtime' / ('daecore-' + suffix)
    path.mkdir(parents=True)
    enroll_runtime(path)
    return level.RuntimeLevel(home, path), path


class Program:
    def __init__(self, store, spawn=launch):
        self.enrollment = store.key[1]
        self.evidence = dict.fromkeys(level.protections(sys.platform), 'denied')
        self.checks = self.starts = 0
        self.spawn = spawn

    def measure(self, outside):
        self.checks += 1
        return self.evidence

    def __call__(self):
        self.starts += 1
        return self.spawn()


@contextmanager
def held_program(tmp_path, spawn=launch):
    store, _ = runtime(tmp_path / 'reader-installation', 'test')
    program = Program(store, spawn)
    with binding.bind_decoder(store, program, daemon=False):
        yield program


@contextmanager
def open_session(tmp_path, spawn):
    with held_program(tmp_path, spawn), session.ExtractionSession() as decoder:
        yield decoder


def supply_program(monkeypatch, select):
    """Supply the platform enrollment's outcome without registering a profile or entering an OS sandbox."""
    if sys.platform == 'win32':
        from daecore.reader_sandbox.installation import Installation

        monkeypatch.setattr(Installation, 'select', lambda self, root, *, full: select(root, True, not full))
        monkeypatch.setattr(Installation, 'program', lambda self, root: select(root, False, False))
    else:
        from daecore.document_extraction.level_probe import ProbeProgram

        monkeypatch.setattr(ProbeProgram, 'for_posix_runtime', classmethod(lambda cls, store: select(store.runtime, None, None)))
