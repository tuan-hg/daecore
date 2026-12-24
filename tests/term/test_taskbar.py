"""Windows Terminal shows a command's progress on its tab and taskbar button, and never after the work ended."""
from __future__ import annotations

import io
import re

import pytest

from daecore import term
from daecore.setup.bootstrap.wizard import InstallWizard
from daecore.term import loader
from tests._helpers.watching import wait_for
from tests.term.streams import ColorTTY, Utf8Pipe


@pytest.fixture(autouse=True)
def _windows_terminal(monkeypatch):
    monkeypatch.setattr(loader, 'DELAY', 0)
    for name, value in (('WT_SESSION', 'a-session'), ('FORCE_COLOR', '1'), ('NO_COLOR', '')):
        monkeypatch.setenv(name, value)


def _told(stream) -> list[str]:
    """What the terminal was told, as ``state;percent``."""
    return re.findall('\x1b\\]9;4;(\\d;\\d+)\x07', stream.getvalue())


def test_a_bar_tells_its_share_and_a_wait_that_it_works():
    out = ColorTTY()
    with term.lifecycle('Refreshing every workspace', stream=out) as flow:
        flow.stage('apply', 'Checking the current index')
        assert wait_for(lambda: _told(out) == ['3;0'])
        with term.Progress('Indexing files', 40, stream=out) as bar:
            bar.update(10)
            assert wait_for(lambda: _told(out)[-1] == '1;25')
        flow.finish('complete')
    assert _told(out)[-1] == '0;0'


@pytest.mark.parametrize('ending', [KeyboardInterrupt, ValueError, None])
def test_the_end_of_the_work_clears_it_whatever_ends_it(ending):
    out = ColorTTY()
    try:
        with term.waiting('Reading status', stream=out):
            assert wait_for(lambda: _told(out))
            if ending is not None:
                raise ending
    except (KeyboardInterrupt, ValueError):
        pass
    assert _told(out)[-1] == '0;0'


def test_a_question_hides_it_until_the_work_goes_on():
    out = ColorTTY()

    def answer():
        assert _told(out)[-1] == '0;0'
        return 'y'

    with term.lifecycle('Adding atlas', stream=out) as flow:
        flow.stage('resolved', 'Checking its files')
        assert wait_for(lambda: _told(out) == ['3;0'])
        assert term.confirm('Add atlas?', stream=out, input_fn=answer)
        flow.stage('apply', 'Indexing its files')
        assert wait_for(lambda: _told(out)[-1] == '3;0')
        flow.finish('complete')


@pytest.mark.parametrize('case', ['another terminal', 'captured'])
def test_nothing_else_is_told_anything(monkeypatch, case):
    out = ColorTTY() if case == 'another terminal' else Utf8Pipe()
    if case == 'another terminal':
        monkeypatch.delenv('WT_SESSION')
    with term.Progress('Indexing files', 40, stream=out) as bar:
        bar.update(10)
        if case == 'another terminal':
            assert wait_for(lambda: 'Indexing files' in out.getvalue())
    assert not _told(out) and '\x1b]' not in out.getvalue()


def test_setups_own_screen_tells_it_too():
    out = ColorTTY()
    wizard = InstallWizard(stream=out)
    with wizard.display():
        wizard.step('models')
        assert wait_for(lambda: _told(out))
        with term.Progress('Downloading the reranker', 200, stream=wizard.transcript) as bar:
            bar.update(150)
            assert wait_for(lambda: _told(out)[-1] == '1;75')
    assert _told(out)[-1] == '0;0'


def test_a_terminal_that_went_away_never_stops_the_work():
    class Gone(io.StringIO):
        encoding = 'utf-8'

        def isatty(self):
            return True

        def write(self, text):
            raise OSError('the terminal is gone')

    from daecore.term.events import ProgressEvent
    from daecore.term.taskbar import Taskbar

    Taskbar(Gone()).show(ProgressEvent('Indexing files', 1, 2))
