"""The one screen an update draws, and the way any step ends the update with its reason on it."""
from __future__ import annotations

import sys
import time
from contextlib import ExitStack
from typing import NoReturn

from daecore import exit_codes, term
from daecore.daemon.update import progress as update_progress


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


def close(flow, status: str, *, title: str | None = None, detail: str | None = None) -> None:
    """End an update's screen: what it warned about, then its result directly beneath."""
    update_progress.tell_warnings()
    flow.finish(status, title=title, detail=detail)


class UpdateScreen:
    """A loader while the update looks at the installation, then one flow once there is work to show.

    ``flow`` is ``None`` until :meth:`begin`, so a run with nothing to do stays one line.
    """

    def __init__(self) -> None:
        self.flow: term.LifecycleFlow | None = None
        self.began = time.time()
        self._loader, self._work = ExitStack(), ExitStack()

    def __enter__(self) -> UpdateScreen:
        if sys.stdout.isatty():
            checking = self._loader.enter_context(term.ChildFlow(stream=sys.stdout))
            # Beneath an install's own title the update was found already.
            checking.stage('preflight', update_progress.CHECK.running if term.continues_screen() else 'Checking for updates')
        return self

    def __exit__(self, *failure) -> None:
        self.end_loader()
        self._work.__exit__(*failure)

    def end_loader(self) -> None:
        self._loader.close()

    def begin(self, title: str, *, numbered: bool) -> term.LifecycleFlow:
        """Open the flow. An update that goes through a runtime's transaction shows its ``numbered`` steps."""
        self.end_loader()
        self.flow = self._work.enter_context(
            term.lifecycle(title, stream=sys.stdout, verdicts={'failed': 'Update failed'}))
        if numbered:
            self._work.enter_context(update_progress.numbered(self.flow))
        return self.flow

    def settle(self, code: int) -> None:
        """Close a flow that a step left open, with what its exit code can honestly say."""
        if self.flow is None or self.flow.finished:
            return
        if code == exit_codes.OK:
            close(self.flow, 'complete', detail='update finished without a final check')
        else:
            close(self.flow, 'failed', detail='update stopped before it finished; see the error above')


__all__ = ['UpdateScreen', 'UpdateStopped', 'close', 'refuse', 'stop']
