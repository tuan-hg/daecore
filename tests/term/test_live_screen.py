"""A watch screen keeps full content on resize and releases its cursor."""
import os
import re

import pytest

from daecore import term
from daecore.term import live_region
from tests.term.shape import terminal_screen
from tests.term.streams import ColorTTY


@pytest.mark.parametrize('plain', [False, True])
def test_screen_redraw_wraps_without_losing_content_and_cleans_up(monkeypatch, plain):
    monkeypatch.setenv('NO_COLOR', '1' if plain else '')
    monkeypatch.setenv('FORCE_COLOR', '1')
    stream = ColorTTY()
    text = 'Workspace Alpha has 120 files and 987 indexed chunks.\nCtrl-C stops only this view.'
    with pytest.raises(KeyboardInterrupt), term.screen(stream) as redraw:
        for width in (100, 24, 80):
            monkeypatch.setenv('COLUMNS', str(width))
            redraw(text)
            visible = ' '.join(' '.join(terminal_screen(stream.getvalue())).split())
            assert visible == ' '.join(text.split())
        raise KeyboardInterrupt
    assert id(stream) not in live_region._LIVE_STREAMS
    assert id(stream) not in live_region._LIVE_RENDERERS
    assert stream.getvalue().rfind('\x1b[?25h') > stream.getvalue().rfind('\x1b[?25l')
    if plain:
        assert not re.search(r'\x1b\[[0-9;]*m', stream.getvalue())


def test_screen_start_failure_releases_slot_and_restores_cursor(monkeypatch):
    from rich.live import Live

    monkeypatch.setenv('FORCE_COLOR', '1')
    stream = ColorTTY()
    start = Live.start

    def fail_after_start(renderer, *args, **kwargs):
        start(renderer, *args, **kwargs)
        raise RuntimeError('display failed')

    with monkeypatch.context() as patch:
        patch.setattr(Live, 'start', fail_after_start)
        with pytest.raises(RuntimeError, match='display failed'), term.screen(stream):
            pytest.fail('a failed display cannot enter its body')
    assert id(stream) not in live_region._LIVE_STREAMS
    assert stream.getvalue().rfind('\x1b[?25h') > stream.getvalue().rfind('\x1b[?25l')
    with term.screen(stream) as redraw:
        redraw('Recovered view')
    assert 'Recovered view' in '\n'.join(terminal_screen(stream.getvalue()))


def test_tall_screen_appends_changed_states_then_resumes_when_it_fits(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.setenv('COLUMNS', '80')
    height = 4
    monkeypatch.setattr(os, 'get_terminal_size', lambda *args: os.terminal_size((80, height)))
    stream = ColorTTY()
    frame = 'Installation\nMemory: 12 usable\nWorkspace Alpha\nWorkspace Beta\nRecovery required\n'
    with term.screen(stream) as redraw:
        redraw(frame)
        first = stream.getvalue()
        redraw(frame, changed=False)
        assert stream.getvalue() == first
        assert 'Recovery required' in first
        assert id(stream) not in live_region._LIVE_RENDERERS
        redraw(frame.replace('12 usable', '13 usable'))
        assert stream.getvalue().count('Recovery required') == 2
        height = 30
        redraw(frame, changed=False)
        assert id(stream) in live_region._LIVE_RENDERERS
        assert 'Recovery required' in '\n'.join(terminal_screen(stream.getvalue()))
    assert id(stream) not in live_region._LIVE_STREAMS
