"""The one screen an update draws, and the way any step ends the update with its reason on it."""
from __future__ import annotations

import sys
from contextlib import ExitStack
from typing import NoReturn

from daecore import exit_codes, term


class UpdateStopped(Exception):
    """The update ends here with ``code``. Its reason is already on screen."""

    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


def stop(label: str, detail: str | None = None, *, fix: str | None = None) -> NoReturn:
    """Show why the update cannot go on, and end it."""
    term.step('fail', label, detail=detail, fix=fix, stream=sys.stderr)
    raise UpdateStopped(exit_codes.FAILED)


def refuse(label: str, detail: str, *, hint: str) -> NoReturn:
    """Show what is wrong with the request itself, and end it before anything starts."""
    term.step('fail', label, detail=detail, stream=sys.stderr)
    term.fix_hint(hint, stream=sys.stderr)
    term.summary('Update request refused', ok=False, stream=sys.stderr)
    raise UpdateStopped(exit_codes.USAGE)


class UpdateScreen:
    """A loader while the update looks at the installation, then one flow once there is work to show.

    ``flow`` is ``None`` until :meth:`begin`, so a run with nothing to do stays one line.
    """

    def __init__(self) -> None:
        self.flow: term.LifecycleFlow | None = None
        self._loader = ExitStack()

    def __enter__(self) -> UpdateScreen:
        if sys.stdout.isatty():
            checking = self._loader.enter_context(term.ChildFlow(stream=sys.stdout))
            checking.stage('preflight', 'Checking the installed version and update requirements')
        return self

    def __exit__(self, *failure) -> None:
        self.end_loader()
        if self.flow is not None:
            self.flow.__exit__(*failure)

    def end_loader(self) -> None:
        self._loader.close()

    def begin(self, title: str) -> term.LifecycleFlow:
        self.end_loader()
        self.flow = term.lifecycle(title, stream=sys.stdout)
        self.flow.__enter__()
        return self.flow

    def settle(self, code: int) -> None:
        """Close a flow that a step left open, with what its exit code can honestly say."""
        if self.flow is None or self.flow.finished:
            return
        if code == exit_codes.OK:
            self.flow.finish('complete', detail='update finished without a final check')
        else:
            self.flow.finish('failed', detail='update stopped before it finished; see the error above')


__all__ = ['UpdateScreen', 'UpdateStopped', 'refuse', 'stop']
