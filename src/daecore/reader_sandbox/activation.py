"""Select, pin and prepare the document reader for an install, a command, or a daemon."""
from __future__ import annotations

import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from daecore import runtime_use
from daecore.document_extraction.level import RuntimeLevel, bind_decoder, installed_decoder
from daecore.paths import home
from daecore.relay_support.runtime_selection import read_runtime_pointer

_PAUSED = 'reading PDF, Word, PowerPoint and HTML files is paused'
_DETAILS = '`daecore doctor` for details'
_FAILURES = (OSError, RuntimeError, ValueError, ImportError, AttributeError)


def _store(stack, root, runtime, *, first):
    selected = Path(runtime) if runtime is not None else read_runtime_pointer(root / 'runtime' / 'current')
    if selected is None or selected.parent != root / 'runtime' or not runtime_use.runtime_use_record(selected):
        raise OSError('no enrolled runtime is selected')
    stack.enter_context(runtime_use.RuntimeUsePin(selected, home=root))
    if first:
        from daecore.security.key_material import home_identity

        home_identity(home=root, create=True)
    return RuntimeLevel(root, selected)


def _program(store, *, first=False, repair=False):
    if sys.platform == 'win32':
        from daecore.reader_sandbox.installation import Installation

        install = Installation(store.home)
        if first or repair:
            program = install.select(store.runtime, first=True, full=first)
            if program is None:
                raise OSError('document reader has not been enrolled')
            return program
        return install.program(store.runtime)
    if sys.platform in ('linux', 'darwin'):
        from daecore.document_extraction.level_probe import ProbeProgram

        return ProbeProgram.for_posix_runtime(store)
    raise OSError('this system has no document reader policy')


@contextmanager
def activate_selected(*, daemon, runtime=None, first=False):
    """Pin the reader for its serving lifetime or command. An approved install also provisions and measures it."""
    if installed_decoder() is not None:
        yield None
        return
    with ExitStack() as pins, ExitStack() as stack:
        note = None
        store = None
        root = home()
        def prepare():
            nonlocal store, note
            try:
                if store is None:
                    with ExitStack() as pin:
                        store = _store(pin, root, runtime, first=first or daemon)
                        pins.enter_context(pin.pop_all())
                return store, _program(store, first=first, repair=daemon)
            except _FAILURES as error:
                if store is not None and (first or daemon):
                    store.check(None, force=True)
                from daecore.file_replace import held_by_another_program

                if isinstance(error, OSError) and held_by_another_program(error):
                    note = f'{_PAUSED}; Daecore will try again on its next start ({error})'
                else:
                    note = f'{_PAUSED} ({error}); {_DETAILS}'
                return store, None

        store, program = prepare()
        if store is not None or daemon:
            stack.enter_context(bind_decoder(store, program, daemon=daemon, prepare=prepare, force=first))
            if not daemon and store.observed().state != 'held' and note is None:
                note = f'{_PAUSED}; {_DETAILS}'
        yield note


def _warn(label: str, detail: str) -> None:
    from daecore import term

    term.step('warn', label, detail=detail, stream=sys.stderr)


@contextmanager
def enroll_reader(runtime=None, *, warn=_warn):
    """A setup or update checks the selected reader before use and reports a pause without failing the install."""
    with activate_selected(daemon=False, runtime=runtime, first=True) as note:
        if note:
            warn('Document reader', note)
        yield note
